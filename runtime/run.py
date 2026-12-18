"""Timed runs: time to first token, decode speed and the time the prefill waits for experts, for a suite of
configurations (eval/configs.py) on one model, plus the output check.

  python runtime/run.py --model olmoe-instruct --suite leads --rate 0.25 --tag a6000_r250

For every configuration: a fresh engine (empty cache), one warm-up prompt (the last prompt of the set, not
measured), then every fifth prompt of the test set in order (20 prompts), batch 1, greedy, 48 tokens per prompt;
the cache carries over from one prompt to the next.
Predictions are read from the files written by predictors/fast.py and baselines/build.py for the same prompts; the
perfect predictor reads the true routing from the trace.
Cache size: --rate, the share of the model's experts that fit in the GPU slots.

Output check: for every prompt the generated tokens and the last step's logits are hashed; all configurations must
give the same hash (`same_as_first_config`), and the tokens must equal the trace's (`mismatch` counts the ones that
do not).

Writes <results>/run_<model>__<set>__<suite>[_tag].json.
"""
import argparse, hashlib, json, os, subprocess, sys
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("runtime", "eval"): sys.path.insert(0, os.path.join(ROOT, d_))
import models, offload, protocol, configs  # noqa: E402
from replay import FilePredictor  # noqa: E402


def env_info():
    import transformers
    cpu = subprocess.run("lscpu | grep 'Model name' | cut -d: -f2", shell=True, capture_output=True, text=True).stdout.strip()
    return dict(gpu=torch.cuda.get_device_name(0), cpu=cpu, torch=torch.__version__, transformers=transformers.__version__)


def trace_rows(z):
    """seq index -> (first row, prompt tokens); ("n", seq) -> end row."""
    seq, phase = z["seq_id"], z["phase"]; rows = {}
    starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]]); ends = np.r_[starts[1:], len(seq)]
    for a, b in zip(starts, ends):
        s = int(seq[a]); rows[s] = (int(a), int((phase[a:b] == 0).sum())); rows[("n", s)] = int(b)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="a name from eval/protocol.py MODELS")
    ap.add_argument("--set", default="promoe", help="the prompt set (the test set)")
    ap.add_argument("--suite", required=True, choices=configs.SUITES, help="the configurations to time (eval/configs.py)")
    ap.add_argument("--rate", type=float, default=0.25, help="cache size: share of the model's experts on the GPU")
    ap.add_argument("--stride", type=int, default=5, help="time every s-th prompt of the set (keeps both datasets of the set represented)")
    ap.add_argument("--limit", type=int, default=20, help="time only the first N of these prompts")
    ap.add_argument("--out-cap", type=int, default=48, help="tokens generated per prompt")
    ap.add_argument("--repeats", type=int, default=1, help="times each configuration is timed")
    ap.add_argument("--tag", default="", help="appended to the result file's name")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=protocol.RESULTS)
    args = ap.parse_args()

    model_id = protocol.MODELS[args.model]; short = protocol.short(args.model)
    z = np.load(os.path.join(ROOT, "traces", f"{short}__{args.set}.npz"))
    seqs = json.loads(str(z["meta"]))["seqs"]
    rows = trace_rows(z)
    tk = z["topk"].astype(np.int64)
    model, tok, info = models.load(model_id, args.device)
    rt = offload.Runtime(model, tok, info, args.device)
    L, E, k = rt.L, rt.E, rt.k
    total = int(round(args.rate * L * E))
    cfgs = configs.suite(args.suite, k, total)
    files = {}

    def predictions(tag):
        if tag not in files: files[tag] = dict(np.load(os.path.join(ROOT, "traces", "predictions", f"{short}__{args.set}__{tag}.npz")))
        return files[tag]

    gc = model.generation_config.eos_token_id
    eos = (set(gc if isinstance(gc, (list, tuple)) else [gc]) | {tok.eos_token_id}) - {None}
    order = list(range(len(seqs)))[::args.stride][:args.limit]
    warm = len(seqs) - 1
    prompts = {i: protocol.build(tok, seqs[i]) for i in order + [warm]}
    print(f"model={model_id} set={args.set} suite={args.suite} prompts={len(order)} repeats={args.repeats} slots={total}/{L * E} ({total / (L * E):.1%}) "
          f"expert={rt.expert_bytes / 1e6:.1f} MB", flush=True)
    results = {c["name"]: dict(config=dict(c), repeats=[]) for c in cfgs}
    ref_hash = {}
    for rep in range(args.repeats):
        for c in cfgs:
            pc = c["pred"]; pred = None
            if pc is not None and pc["kind"] == "perfect":
                pred = FilePredictor(None, None, pc["leads"], k, rows, L, E, tk=tk)
            elif pc is not None:
                f = predictions(pc["tag"])
                pred = FilePredictor(f[pc["array"]], f["leads"].tolist(), pc["leads"], pc["m"] or k, rows, L, E)
            rt.configure(caps=c["caps"], nchunks=c["nchunks"], predictor=pred, fetch_n=c.get("fetch"), protect_n=c.get("protect"))
            per = []
            for j, i in enumerate([warm] + order):
                r = seqs[i]
                g = rt.generate(torch.tensor([prompts[i]]), min(r["n_decode"] + 1, args.out_cap), eos, i, r["generated"])
                if j == 0: continue                         # warm-up prompt, not measured
                h = hashlib.sha1(np.asarray(g["tokens"], dtype=np.int64).tobytes() + g["last_logits"].numpy().tobytes()).hexdigest()[:16]
                ref_hash.setdefault(i, h)
                per.append(dict(seq=i, dataset=r["dataset"], n_prompt=g["n_prompt"], n_decode=g["n_decode"], decode_s=g["decode_s"], ttft=g["ttft"],
                                stall_prefill=g["stall_prefill"], mismatch=g["mismatches"], same_as_first_config=h == ref_hash[i]))
            results[c["name"]]["repeats"].append(dict(prompts=per))
            nd = sum(p["n_decode"] for p in per); ds = sum(p["decode_s"] for p in per)
            print(f"  rep {rep} {c['name']:22s} {nd / max(ds, 1e-9):7.2f} tok/s  TTFT {np.mean([p['ttft'] for p in per]) * 1e3:7.1f} ms  "
                  f"identical={all(p['same_as_first_config'] for p in per)} trace-mismatch={sum(p['mismatch'] for p in per)}", flush=True)
    keep = ("model", "set", "suite", "rate", "stride", "limit", "out_cap", "repeats", "tag")
    out = dict(model=model_id, set=args.set, suite=args.suite, args={a: getattr(args, a) for a in keep}, env=env_info(), L=L, E=E, k=k, slots=total,
               expert_mb=rt.expert_bytes / 1e6, results=results)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"run_{short}__{args.set}__{args.suite}{('_' + args.tag) if args.tag else ''}.json")
    json.dump(out, open(path, "w"), indent=1, default=float)
    print(f"saved {path}")
    rt.close()


if __name__ == "__main__":
    main()
