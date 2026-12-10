"""Real runs (plan.md WP-F): measured TTFT, decode speed, stall time and cache statistics for a suite of
configurations on one model and one prompt set, plus the output check.

  python runtime/run.py --model ds-moe-16b --set hobbit --suite e2 --limit 20 --repeats 3
  python runtime/run.py --model olmoe --set dev-gsm8k --suite e2 --rate 0.25

For every (repeat, configuration): a fresh engine (cold cache), one warm-up prompt (the last prompt of the set,
not measured), then the prompts in order, batch 1, greedy. Predictions come from the dumps written by
predictors/fast.py and baselines/build.py for the same prompts, or from an inline predictor.
Memory setting: --rate (share of routed experts that fit on the GPU), --gb (GPU budget: non-expert weights +
reserve + expert cache), or neither = every slot that fits on this GPU.

Output check (E9): for every prompt the generated tokens and the last step's logits are hashed; all
configurations must give the same hash, and the tokens must equal the trace's (collected with on-demand LRU).

Writes <results>/run_<model>__<set>__<suite>[_tag].json.
"""
import argparse, hashlib, json, os, subprocess, sys, time
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("runtime", "eval", "analysis", "predictors"): sys.path.insert(0, os.path.join(ROOT, d_))
import models, offload, protocol, configs, linkcheck  # noqa: E402
from rt_predictors import DumpPredictor, GateInline, TablesInline  # noqa: E402
from headroom import truth  # noqa: E402


def env_info(dev="cuda:0"):
    q = lambda a: subprocess.run(a, shell=True, capture_output=True, text=True).stdout.strip()
    import transformers
    bus = q("nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader").lower().replace("00000000", "0000")
    return dict(gpu=torch.cuda.get_device_name(0), driver=q("nvidia-smi --query-gpu=driver_version --format=csv,noheader"), torch=torch.__version__,
                transformers=transformers.__version__, pcie_speed=q(f"cat /sys/bus/pci/devices/{bus}/current_link_speed"),
                pcie_width=q(f"cat /sys/bus/pci/devices/{bus}/current_link_width"), cpu=q("lscpu | grep 'Model name' | cut -d: -f2").strip(),
                gpu_mem_other_mb=q("nvidia-smi --query-gpu=memory.used --format=csv,noheader"))


def trace_rows(z):
    """seq index -> (first row, prompt tokens); ("n", seq) -> end row."""
    seq, phase = z["seq_id"], z["phase"]; rows = {}
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]]); ends = np.r_[starts[1:], len(seq)]
    for a, b in zip(starts, ends):
        s = int(seq[a]); rows[s] = (int(a), int((phase[a:b] == 0).sum())); rows[("n", s)] = int(b)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmoe")
    ap.add_argument("--set", default="dev-gsm8k")
    ap.add_argument("--suite", default="e2")
    ap.add_argument("--only", nargs="*", default=None, help="run only these configuration names")
    ap.add_argument("--rate", type=float, default=None, help="cache rate: share of routed experts on the GPU")
    ap.add_argument("--gb", type=float, default=None, help="GPU memory budget in GB")
    ap.add_argument("--limit", type=int, default=None, help="measure only the first N prompts (after --stride)")
    ap.add_argument("--stride", type=int, default=1, help="measure every s-th prompt of the set (keeps every dataset / input length of the set represented)")
    ap.add_argument("--out-cap", type=int, default=None, help="cap the output length (the trace's length otherwise)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--far", type=int, default=8)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=protocol.RESULTS)
    args = ap.parse_args()

    spec = protocol.spec(args.model); short = spec["id"].split("/")[-1]
    z = np.load(os.path.join(ROOT, "traces", f"{short}__{args.set}.npz"))
    meta = json.loads(str(z["meta"])); seqs = meta["seqs"]
    rows = trace_rows(z)
    tr = {kk: z[kk] for kk in ("topk", "seq_id", "phase")}
    tk = tr["topk"].astype(np.int64)
    model, tok, info = models.load(spec["id"], args.device)
    rt = offload.Runtime(model, tok, info, args.device)
    L, E, k = rt.L, rt.E, rt.k
    total = rt.max_slots
    if args.rate is not None: total = min(total, int(round(args.rate * L * E)))
    if args.gb is not None: total = min(total, int((args.gb - rt.non_expert_gb - 1.5) * 1e9 // rt.expert_bytes))
    freq = None
    tp = os.path.join(ROOT, "traces", f"{short}__train.npz")
    if os.path.exists(tp):
        zt = np.load(tp); freq = np.zeros((L, E)); t_ = zt["topk"]
        for T in range(L): freq[T] = np.bincount(t_[:, T].ravel(), minlength=E)
    cfgs = configs.suite(args.suite, L, E, k, total, freq, far=args.far)
    if args.only: cfgs = [c for c in cfgs if c["name"] in args.only]
    dumps = {}

    def get_dump(tag):
        if tag not in dumps:
            p = os.path.join(ROOT, "traces", "predictions", f"{short}__{args.set}__{tag}.npz")
            dumps[tag] = dict(np.load(p)) if os.path.exists(p) else None
        return dumps[tag]

    gc = model.generation_config.eos_token_id
    eos = (set(gc if isinstance(gc, (list, tuple)) else [gc]) | {tok.eos_token_id}) - {None}
    order = list(range(len(seqs)))[::args.stride][:args.limit]
    warm = len(seqs) - 1
    prompts = {i: protocol.build(tok, seqs[i], spec["chat"])[0] for i in order + [warm]}
    print(f"model={spec['id']} set={args.set} suite={args.suite} prompts={len(order)} repeats={args.repeats} slots={total}/{L * E} ({total / (L * E):.1%}) "
          f"non-expert={rt.non_expert_gb:.2f} GB expert={rt.expert_bytes / 1e6:.1f} MB", flush=True)
    linkcheck.check(where="before the first repeat", dev=args.device)
    results = {c["name"]: dict(config={kk: v for kk, v in c.items() if kk != "fixed"}, n_fixed=len(c.get("fixed", ())), repeats=[]) for c in cfgs}
    ref_hash = {}
    for rep in range(args.repeats):
        for c in cfgs:
            pc = c["pred"]; pred = None
            if pc is not None:
                if pc["kind"] == "perfect": pred = DumpPredictor(None, None, pc["horizons"], k, rows, L, E, k, tk=tk)
                elif pc["kind"] == "dump":
                    d = get_dump(pc["tag"])
                    if d is None or pc["array"] not in d or not all(h in d["horizons"] for h in pc["horizons"]) or (d[pc["array"]][:, :, list(d["horizons"]).index(pc["horizons"][0])] == 255).all():
                        if rep == 0: print(f"  {c['name']:22s} skipped: no dump {pc['tag']}/{pc['array']}"); results.pop(c["name"], None)
                        continue
                    pred = DumpPredictor(d[pc["array"]], d["horizons"].tolist(), pc["horizons"], pc["m"] or k, rows, L, E, k)
                elif pc["kind"] == "gate_inline": pred = GateInline(rt, p=max(pc["horizons"]))
                elif pc["kind"] == "tables_inline": pred = TablesInline(rt, pc["horizons"])
            rt.configure(caps=c["caps"], policy=c["policy"], nchunks=c["nchunks"], clear_stale=c["clear_stale"], fixed=c.get("fixed", ()), predictor=pred, reorder=c["reorder"],
                         fetch_n=c.get("fetch"), protect_n=c.get("protect"))
            per = []
            for j, i in enumerate([warm] + order):
                r = seqs[i]; cap = min(r["n_decode"] + 1, args.out_cap or (1 << 30))
                g = rt.generate(torch.tensor([prompts[i]]), cap, eos=eos if r["eos"] else (), seq_index=i, expect=r["generated"])
                if j == 0: continue                         # warm-up prompt, not measured
                h = hashlib.sha1(np.asarray(g["tokens"], dtype=np.int64).tobytes() + g["last_logits"].numpy().tobytes()).hexdigest()[:16]
                ref_hash.setdefault(i, h)
                per.append(dict(seq=i, dataset=r["dataset"], length=r["length"], n_prompt=g["n_prompt"], n_decode=g["n_decode"], ttft=g["ttft"], decode_s=g["decode_s"], stall_prefill=g["stall_prefill"],
                                stall_decode=g["stall_decode"], mismatch=g["mismatches"], same_as_first_config=h == ref_hash[i]))
            st = rt.eng.stats(); st.pop("source", None)
            extra = {}
            if isinstance(pred, GateInline): extra = dict(pred_calls=pred.calls, pred_us=pred.seconds / max(pred.calls, 1) * 1e6)
            if isinstance(pred, TablesInline): extra = dict(pred_calls=pred.calls, gate_us=pred.t_gate / max(pred.calls, 1) * 1e6, tables_us=pred.t_tables / max(pred.calls, 1) * 1e6); pred.close()
            results[c["name"]]["repeats"].append(dict(prompts=per, engine=st, link_gb_s=rt.copy_bytes / max(rt.copy_s, 1e-9) / 1e9, **extra))
            if rt.copy_bytes > 2e9: linkcheck.check(rt.copy_bytes / max(rt.copy_s, 1e-9) / 1e9, f"rep {rep} {c['name']}", dev=args.device)
            nd = sum(p["n_decode"] for p in per); ds = sum(p["decode_s"] for p in per)
            print(f"  rep {rep} {c['name']:22s} {nd / max(ds, 1e-9):7.2f} tok/s  TPOT {ds / max(nd, 1) * 1e3:7.2f} ms  TTFT {np.mean([p['ttft'] for p in per]) * 1e3:7.1f} ms  "
                  f"loading {sum(p['stall_decode'] for p in per) / max(ds, 1e-9):5.1%}  hit {st['hit_rate']:.3f}  identical={all(p['same_as_first_config'] for p in per)} "
                  f"trace-mismatch={sum(p['mismatch'] for p in per)}", flush=True)
    out = dict(model=spec["id"], set=args.set, suite=args.suite, args=vars(args), env=env_info(), L=L, E=E, k=k, slots=total, max_slots=rt.max_slots,
               non_expert_gb=rt.non_expert_gb, expert_mb=rt.expert_bytes / 1e6, results=results)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"run_{short}__{args.set}__{args.suite}{('_' + args.tag) if args.tag else ''}.json")
    json.dump(out, open(path, "w"), indent=1, default=float)
    print(f"saved {path}")
    rt.close()


if __name__ == "__main__":
    main()
