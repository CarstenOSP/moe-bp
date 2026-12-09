"""Replay sweeps for one (model, prompt set): the full curves behind E4, E5 and E7 (plan.md section 5), with the
self-checks run first. Uses the engine-driven replay (analysis/sim.py), the model's measured compute profile
(runtime/profile_compute.py) and the link rate measured in the real runtime.

  python eval/replay_matrix.py --model ds-moe-16b --set promoe

Sections of <results>/replay_<model>__<set>.json:
  memory_rate   every system at cache rates 1/64 ... 3/4 (share of routed experts on the GPU)
  memory_gb     every system at GPU budgets 7 ... 24 GB (budget = non-expert weights + 1.5 GB reserve + expert cache)
  lookahead     gate and tables acting on 0, 1, 2, 3, 4 layers ahead, and with the far horizon
  link          link at 4 / 16 / 25 / 32 GB/s and the measured rate
  compute       compute at 0.5x and 2x
  fetch         experts fetched per prediction: k, 2k, top quarter (Fate), link capacity (Fate's n)
Every row carries ms per token, TTFT, stall, loading share, hit rate, the source of needed experts, prediction
accuracy, fetch rate and GoodPred.
"""
import argparse, json, os, sys, time
from multiprocessing import get_context
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("analysis", "eval"): sys.path.insert(0, os.path.join(ROOT, d_))
import sim, configs, protocol  # noqa: E402

RATES = [1 / 64, 1 / 32, 1 / 16, 1 / 8, 3 / 16, 1 / 4, 3 / 8, 1 / 2, 3 / 4]
BUDGETS = [7, 8, 12, 16, 20, 24]
LINKS = [4, 16, 25, 32]


def work(cfg):
    if not sim.available(cfg): return None
    return sim.simulate(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmoe")
    ap.add_argument("--set", default="dev-gsm8k")
    ap.add_argument("--limit-seqs", type=int, default=None)
    ap.add_argument("--out-cap", type=int, default=None)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--far", type=int, default=8)
    ap.add_argument("--out", default=protocol.RESULTS)
    args = ap.parse_args()
    short = protocol.MODELS[args.model]["id"].split("/")[-1]
    G = sim.load_unit(short, args.set, tags=("warm", "cold", "baselines"), limit_seqs=args.limit_seqs, out_cap=args.out_cap)
    L, E, k = G["L"], G["E"], G["k"]; pr = G["profile"]
    base = sim.base_cfg()
    prefill_only = int((G["phase"] == 1).sum()) == 0          # a prefill set: report TTFT instead of ms per token
    val = "ttft_ms" if prefill_only else "ms_per_token"
    chk = None
    if not prefill_only:
        chk = sim.self_checks(base)
        print(f"{short} / {args.set}: tokens={len(G['seq'])} decode={int((G['phase'] == 1).sum())}; self-checks passed "
              f"(compute {chk['compute_ms']:.2f} ms/token, transfer {chk['transfer_ms']:.3f} ms/expert, no cache {chk['on_demand_ms']:.1f} ms/token)")
    else:
        print(f"{short} / {args.set}: tokens={len(G['seq'])}, prefill only; the numbers below are TTFT in ms")
    freq = None
    tp = os.path.join(ROOT, "traces", f"{short}__train.npz")
    if os.path.exists(tp):
        t_ = np.load(tp)["topk"]; freq = np.stack([np.bincount(t_[:, T].ravel(), minlength=E) for T in range(L)]).astype(float)
    slots_gb = lambda B: int((B - pr["non_expert_gb"] - 1.5) * 1e9 // (G["expert_mb"] * 1e6))
    jobs = []

    def add(section, cfg, **tags): jobs.append(dict(cfg, section=section, **tags))
    for r in RATES:
        for c in configs.suite("e4", L, E, k, max(k, int(round(r * L * E))), freq, far=args.far): add("memory_rate", sim.from_run_config(c, base), rate=r)
    for B in BUDGETS:
        n = min(slots_gb(B), L * E)
        if n < k: continue
        for c in configs.suite("e4", L, E, k, n, freq, far=args.far): add("memory_gb", sim.from_run_config(c, base), gb=B, slots=n)
    total = min(slots_gb(24), L * E)
    if total >= L * E: total = L * E // 4               # the model fits at 24 GB: use a quarter of the experts for the sensitivity sweeps
    common = dict(base, caps=total, policy="lru", nchunks=3, reorder=True, clear_stale=True, m=k)
    far = min(args.far, L - 1)
    for pred in ("warm/gate", "warm/tables", "baselines/mlp", "perfect"):
        for hs in ([], [1], [1, 2], [1, 2, 3], [1, 2, 3, 4], [far], [1, far], [1, 2, 4, far], [1, 4, far, min(16, L - 1)]):
            add("lookahead", dict(common, pred=pred if hs else "none", horizons=hs, name=pred), hset=",".join(map(str, hs)) or "-")
    std = [c for c in configs.suite("e4", L, E, k, total, freq, far=args.far) if c["name"] in ("on-demand", "lru", "eap", "moe-inf", "fate", "hobbit", "promoe", "ours-near", "ours", "perfect", "perfect-far")]
    for g in LINKS + [base["gb_per_s"]]:
        for c in std: add("link", sim.from_run_config(c, dict(base, gb_per_s=g)), link=g)
    for cs in (0.5, 1.0, 2.0):
        for c in std: add("compute", sim.from_run_config(c, dict(base, compute_scale=cs)), scale=cs)
    for pred in ("warm/gate", "warm/tables"):
        for m in (k, min(2 * k, E), "p75", "link"):
            for hs in ([1], [1, far]):
                add("fetch", dict(common, pred=pred, horizons=hs, m=m, name=pred), hset=",".join(map(str, hs)))
    t0 = time.time()
    with get_context("fork").Pool(min(args.workers, len(jobs))) as pool:
        res = pool.map(work, jobs, chunksize=1)
    res = [r for r in res if r is not None]
    print(f"replayed {len(res)} of {len(jobs)} configurations in {time.time() - t0:.0f}s (the rest have no prediction dump)")
    for r in res: r.pop("fixed", None); r.pop("preload", None)
    by = {}
    for r in res: by.setdefault(r["section"], []).append(r)
    names = ["on-demand", "lru-layer", "lru", "static", "eap", "moe-inf", "fate", "hobbit", "promoe", "promoe-stride", "ours-near", "ours", "perfect", "perfect-far",
             "eap-paper", "fate-paper", "hobbit-paper", "promoe-paper", "ours-layer"]
    for sect, key, vals, fmt in (("memory_rate", "rate", RATES, lambda v: f"{v:.3f}"), ("memory_gb", "gb", BUDGETS, lambda v: f"{v} GB")):
        rows = by.get(sect, [])
        vals = [v for v in vals if any(r[key] == v for r in rows)]
        print(f"\n{'TTFT (ms)' if prefill_only else 'decode ms per token'} by {key}")
        print(f"{'system':16s} " + " ".join(f"{fmt(v):>8s}" for v in vals))
        for nm in names:
            cells = [next((r[val] for r in rows if r["name"] == nm and r[key] == v), None) for v in vals]
            if any(c is not None for c in cells): print(f"{nm:16s} " + " ".join("       -" if c is None else f"{c:8.2f}" for c in cells))
    rows = by.get("lookahead", [])
    hsets = list(dict.fromkeys(r["hset"] for r in rows))
    print(f"\ndecode ms per token by layers acted on, {total} slots ({total / (L * E):.0%})")
    print(f"{'predictor':16s} " + " ".join(f"{h:>9s}" for h in hsets))
    for nm in ("warm/gate", "warm/tables", "baselines/mlp", "perfect"):
        cells = [next((r[val] for r in rows if r["name"] == nm and r["hset"] == h), None) for h in hsets]
        if any(c is not None for c in cells): print(f"{nm:16s} " + " ".join("        -" if c is None else f"{c:9.2f}" for c in cells))
    rows = by.get("link", [])
    links = sorted(set(r["link"] for r in rows))
    print("\ndecode ms per token by link rate (GB/s)")
    print(f"{'system':16s} " + " ".join(f"{g:8.1f}" for g in links))
    for nm in names:
        cells = [next((r[val] for r in rows if r["name"] == nm and r["link"] == g), None) for g in links]
        if any(c is not None for c in cells): print(f"{nm:16s} " + " ".join("       -" if c is None else f"{c:8.2f}" for c in cells))
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"replay_{short}__{args.set}.json")
    json.dump(dict(model=short, set=args.set, L=L, E=E, k=k, expert_mb=G["expert_mb"], slots_24gb=min(slots_gb(24), L * E), slots_sensitivity=total, checks=chk,
                   constants=dict(pre=base["pre"], ex1=base["ex1"], gb_per_s=base["gb_per_s"], prefill=base["prefill"]), sections=by), open(path, "w"), indent=1, default=float)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
