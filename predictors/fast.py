"""Python side of the bounded C predictor (predictors/fastpred.c): offline replay over traces, scoring in every
paper's accuracy definition, prediction dumps for the replay / runtime, and the inline wrapper used by the
real runtime (plan.md WP-D).

Offline:
  python predictors/fast.py --model olmoe --score dev-gsm8k dev-humaneval dev-wikitext --name dev
  python predictors/fast.py --model ds-moe-16b --warm train --score hobbit            # warmed on the training split
  python predictors/fast.py --model ds-moe-16b --score hobbit --tag cold              # cold start
Writes <results>/fast_<model>__<name>[_tag].json and, with --dump, traces/predictions/<model>__<name>__<tag>.npz
holding `tables` (bounded tables + gate; the paper's configuration), `tables_only` and `gate` arrays
[N, L, H, m] for the scored tokens (rows line up with the scored traces, concatenated in the order given).

The predictor state is one instance per lookahead d. Sizes are reported at 3 bits per counter.
"""
import argparse, ctypes, json, os, sys, time
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "analysis")); sys.path.insert(0, os.path.join(ROOT, "eval")); sys.path.insert(0, HERE)
from headroom import load, truth, ranked  # noqa: E402
import metrics, protocol  # noqa: E402

MAXE, MAXK, NV = 128, 16, 7
ALL = (1 << (NV + 1)) - 1          # every input: 7 vote tables + gate
TABLES = (1 << NV) - 1             # vote tables only
GATE_BIT = 1 << NV


class Inputs(ctypes.Structure):
    _fields_ = [("tok", ctypes.c_int), ("prev_tok", ctypes.c_int), ("pprev_tok", ctypes.c_int), ("has_prev", ctypes.c_int),
                ("src", ctypes.c_uint8 * MAXK), ("prev_set", ctypes.c_uint8 * MAXK), ("has_heur", ctypes.c_int), ("heur", ctypes.c_float * MAXE)]


def lib():
    so = os.path.join(HERE, "libfastpred.so")
    src = os.path.join(HERE, "fastpred.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        assert os.system(f"gcc -O3 -march=native -shared -fPIC -o {so} {src} -lm") == 0
    L = ctypes.CDLL(so)
    L.pred_new.restype = ctypes.c_void_p
    L.pred_new.argtypes = [ctypes.c_int] * 6 + [ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int]
    L.pred_free.argtypes = [ctypes.c_void_p]
    L.pred_bytes.restype = ctypes.c_double; L.pred_bytes.argtypes = [ctypes.c_void_p, ctypes.c_int]
    L.pred_predict.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(Inputs), ctypes.c_void_p, ctypes.c_int]
    L.pred_update.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    L.pred_run.argtypes = [ctypes.c_void_p, ctypes.c_long] + [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_int]
    L.pred_prefill_layer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4
    assert L.pred_sizeof_inputs() == ctypes.sizeof(Inputs)
    return L


G = {}


def run_horizon(job):
    """One lookahead: replay warm + scored tokens; return ranked predictions for the scored tokens."""
    d, mask = job["d"], job["mask"]
    C = lib()
    L, E, k, m = G["L"], G["E"], G["k"], G["m"]
    p = C.pred_new(L, E, k, d, job["log2rows"], job["log2rows_early"], job["lr"], job["blr"], 7, mask)
    xf = G["xf"]
    heur = np.ascontiguousarray(xf[:, :, d - 1, :]).view(np.uint16) if (xf is not None and d <= xf.shape[2] and mask & GATE_BIT) else None
    N = len(G["tok"])
    out = np.empty((N, L, m), dtype=np.uint8)
    t0 = time.time()
    C.pred_run(p, N, G["tk"].ctypes.data, G["rk"].ctypes.data, G["tok"].ctypes.data, G["seq"].ctypes.data,
               heur.ctypes.data if heur is not None else None, out.ctypes.data, m, 1)
    dt = time.time() - t0
    size = dict(tables_mb=C.pred_bytes(p, 0) / 1e6, early_mb=C.pred_bytes(p, 1) / 1e6, combiner_mb=C.pred_bytes(p, 2) / 1e6)
    C.pred_free(p)
    return dict(d=d, mask=mask, out=out[G["n_warm"]:], us_per_lookup=dt / (N * L) * 1e6, size=size)


def gate_dump(tr, horizons, m, L, E):
    """The cross-layer gate alone (Fate / HOBBIT): top-m of layer T-d's router input through layer T's router."""
    N = len(tr["token_id"])
    P = np.full((N, L, len(horizons), m), 255, dtype=np.uint8)
    xf = tr.get("xlayer_full"); xi = tr.get("xlayer")              # both are missing in the slim traces: no gate predictions then
    for hi, d in enumerate(horizons):
        if d >= L: continue
        if xf is not None and d <= xf.shape[2]:
            v = xf[:, :L - d, d - 1, :].astype(np.float32)
            P[:, d:, hi, :] = np.argsort(-v, axis=-1, kind="stable")[..., :m]
        elif xi is not None and d <= xi.shape[2]:
            w = min(m, xi.shape[3]); P[:, d:, hi, :w] = xi[:, :L - d, d - 1, :w]
    return P


def trace_path(model, set_name):
    return os.path.join(ROOT, "traces", f"{protocol.spec(model)['id'].split('/')[-1]}__{set_name}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmoe")
    ap.add_argument("--warm", nargs="*", default=[], help="sets replayed first (updates only, not scored)")
    ap.add_argument("--score", nargs="+", required=True, help="sets scored, in this order")
    ap.add_argument("--name", default=None, help="name of the scored unit (default: the scored sets joined by +)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 3, 4, 6, 8, 12, 16])
    ap.add_argument("--log2rows", type=int, default=13, help="rows per keyed table = 2^this (13 -> about 1 MB per lookahead at 64 experts)")
    ap.add_argument("--log2rows-early", type=int, default=11)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--bias-lr", type=float, default=0.02)
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=protocol.RESULTS)
    args = ap.parse_args()

    name = args.name or "+".join(args.score)
    paths = [trace_path(args.model, s) for s in args.warm + args.score]
    tr, meta = load(paths, extra=("xlayer_full",))
    E, k, L = meta["num_experts"], meta["topk"], meta["num_moe_layers"]
    n_warm = int(sum(len(np.load(trace_path(args.model, s))["token_id"]) for s in args.warm))
    m = min(16, E)
    horizons = [d for d in args.horizons if d <= L]
    G.update(tk=np.ascontiguousarray(truth(tr, k).astype(np.uint8)), rk=np.ascontiguousarray(ranked(tr, k).astype(np.uint8)),
             tok=np.ascontiguousarray(tr["token_id"].astype(np.int32)), seq=np.ascontiguousarray(tr["seq_id"].astype(np.int32)),
             xf=tr.get("xlayer_full"), L=L, E=E, k=k, m=m, n_warm=n_warm)
    base = dict(log2rows=args.log2rows, log2rows_early=args.log2rows_early, lr=args.lr, blr=args.bias_lr)
    jobs = [dict(base, d=d, mask=mk) for d in horizons for mk in (ALL, TABLES)]
    t0 = time.time()
    with get_context("fork").Pool(min(args.workers, len(jobs))) as pool:
        res = pool.map(run_horizon, jobs, chunksize=1)
    sl = slice(n_warm, None)
    tk, rk, phase = G["tk"][sl], G["rk"][sl], tr["phase"][sl]
    wl = tr["workload"][sl]
    P = {"tables": np.stack([r["out"] for r in res if r["mask"] == ALL], axis=2), "tables_only": np.stack([r["out"] for r in res if r["mask"] == TABLES], axis=2)}
    P["gate"] = gate_dump({kk: (v[sl] if kk != "workload" else v) for kk, v in tr.items()}, horizons, m, L, E)
    scores = {nm: metrics.score_dump(P[nm], horizons, tk, rk, phase, k, E, by=wl if len(args.score) > 1 else None) for nm in P}
    size = next(r["size"] for r in res if r["d"] == horizons[0] and r["mask"] == ALL)
    us = float(np.mean([r["us_per_lookup"] for r in res if r["mask"] == ALL]))
    print(f"model={meta['model']} warm={args.warm} score={args.score} tokens={len(tk)} decode={int((phase == 1).sum())} layers={L} experts={E} k={k} "
          f"replayed {len(jobs)} runs in {time.time() - t0:.0f}s ({us:.2f} us per lookup, predict + update)")
    print(f"state per lookahead: tables {size['tables_mb']:.2f} MB, early tables {size['early_mb']:.2f} MB, combiner {size['combiner_mb']:.2f} MB")
    for sect, lab in (("late", "layers T >= d"), ("all", "all layers (T < d predicted from the previous token)")):
        print(f"accuracy = |top-k predicted ∩ true| / k on decode tokens, {lab}")
        print(f"{'d':>3} | {'gate':>6} {'tables':>6} {'t+gate':>6} | 2k: {'gate':>6} {'t+gate':>6} | p75: {'gate':>6} {'t+gate':>6} | top-1 (a/b): {'gate':>11} {'t+gate':>11}")
        f = lambda v: "   -  " if v is None else f"{v:6.3f}"
        for d in horizons:
            g, to, t = scores["gate"][d][sect], scores["tables_only"][d][sect], scores["tables"][d][sect]
            print(f"{d:>3} | {f(g['acc_k'])} {f(to['acc_k'])} {f(t['acc_k'])} |     {f(g['acc_2k'])} {f(t['acc_2k'])} |      {f(g['fate_p75'])} {f(t['fate_p75'])} |"
                  f"              {g['hobbit_a']:.3f}/{g['hobbit_b']:.3f} {t['hobbit_a']:.3f}/{t['hobbit_b']:.3f}")
    os.makedirs(args.out, exist_ok=True)
    short = meta["model"].split("/")[-1]
    tag = args.tag or ("warm" if args.warm else "cold")
    json.dump(dict(model=meta["model"], warm=args.warm, score=args.score, args=vars(args), horizons=horizons, size=size, us_per_lookup=us, scores=scores),
              open(os.path.join(args.out, f"fast_{short}__{name}_{tag}.json"), "w"), indent=1)
    if args.dump:
        os.makedirs(os.path.join(ROOT, "traces", "predictions"), exist_ok=True)
        path = os.path.join(ROOT, "traces", "predictions", f"{short}__{name}__{tag}.npz")
        np.savez(path, horizons=np.array(horizons), seq_id=tr["seq_id"][sl], phase=phase, sets=np.array(args.score), **P)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
