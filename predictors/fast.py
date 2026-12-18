"""Python side of our predictor (predictors/fastpred.c): replay over the recorded traces, prediction accuracy, and
the prediction files that the timed runs read.

  python predictors/fast.py --model olmoe-instruct
The predictor first replays the training set (it learns from it; these tokens are not scored) and then the test set,
on which it keeps learning. It is replayed twice per lead: with the heuristic (`tables`, the paper's predictor) and
without it (`tables_only`, the vote tables alone). Writes
  <results>/fast_<model>__promoe_warm.json            accuracy of both, and the predictor's state size
  traces/predictions/<model>__promoe__warm.npz        `tables` [N, L, leads, m]: our predictions for the test set's
                                                      tokens, the m best experts, best first
  traces/predictions/<model>__promoe__heuristic.npz   `gate`: the same for the heuristic alone, as Fate and HOBBIT use it

There is one predictor instance per lead d. Sizes are reported at 3 bits per counter.
"""
import argparse, ctypes, json, os, sys
from multiprocessing import get_context
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "eval")); sys.path.insert(0, HERE)
from trace_io import load  # noqa: E402
import metrics, protocol  # noqa: E402

WARM, SCORE = "train", "promoe"    # the set the predictor is warmed up on, and the test set
LEADS = (1, 2, 4, 8)               # the leads of the paper
HOBBIT_LEADS = (1, 2, 3)           # HOBBIT applies the heuristic to the next three layers; Fate uses lead 1
LOG2ROWS, LOG2ROWS_EARLY = 13, 11  # rows per keyed table: 2^13, and 2^11 for the tables of the first d layers
LR, BIAS_LR = 0.05, 0.02           # learning rates of the combiner's weights and bias
M = 16                             # experts kept per prediction, best first
NV = 7
ALL = (1 << (NV + 1)) - 1          # every input: 7 vote tables + heuristic
TABLES = (1 << NV) - 1             # vote tables only


def lib():
    so = os.path.join(HERE, "libfastpred.so")
    src = os.path.join(HERE, "fastpred.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        assert os.system(f"gcc -O3 -march=native -shared -fPIC -o {so} {src} -lm") == 0
    C = ctypes.CDLL(so)
    C.pred_new.restype = ctypes.c_void_p
    C.pred_new.argtypes = [ctypes.c_int] * 6 + [ctypes.c_double, ctypes.c_double, ctypes.c_int]
    C.pred_free.argtypes = [ctypes.c_void_p]
    C.pred_bytes.restype = ctypes.c_double; C.pred_bytes.argtypes = [ctypes.c_void_p, ctypes.c_int]
    C.pred_run.argtypes = [ctypes.c_void_p, ctypes.c_long] + [ctypes.c_void_p] * 6 + [ctypes.c_int]
    return C


G = {}


def run_lead(job):
    """One lead, with or without the heuristic: replay the training and the test tokens; return the ranked predictions for the test tokens."""
    d, mask = job
    C = lib()
    L, E, k = G["L"], G["E"], G["k"]
    p = C.pred_new(L, E, k, d, LOG2ROWS, LOG2ROWS_EARLY, LR, BIAS_LR, mask)
    heur = np.ascontiguousarray(G["xf"][:, :, d - 1, :]).view(np.uint16) if mask == ALL else None
    N = len(G["tok"])
    out = np.empty((N, L, M), dtype=np.uint8)
    C.pred_run(p, N, G["tk"].ctypes.data, G["rk"].ctypes.data, G["tok"].ctypes.data, G["seq"].ctypes.data, heur.ctypes.data if heur is not None else None, out.ctypes.data, M)
    size = dict(tables_mb=C.pred_bytes(p, 0) / 1e6, early_mb=C.pred_bytes(p, 1) / 1e6, combiner_mb=C.pred_bytes(p, 2) / 1e6)
    C.pred_free(p)
    return dict(d=d, mask=mask, out=out[G["n_warm"]:], size=size)


def gate_file(xf, leads, L):
    """The cross-layer heuristic alone (Fate, HOBBIT): for layer T, the M experts with the highest logits when layer T-d's
    router input is put through layer T's router. xf [N, L, 8, E] from the trace; returns [N, L, leads, M], 255 = no prediction."""
    P = np.full((len(xf), L, len(leads), M), 255, dtype=np.uint8)
    for i, d in enumerate(leads):
        v = xf[:, :L - d, d - 1, :].astype(np.float32)
        P[:, d:, i, :] = np.argsort(-v, axis=-1, kind="stable")[..., :M]
    return P


def trace_path(model, set_name):
    return os.path.join(ROOT, "traces", f"{protocol.short(model)}__{set_name}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="a name from eval/protocol.py MODELS")
    ap.add_argument("--workers", type=int, default=16, help="processes; one replay per lead, with and without the heuristic")
    ap.add_argument("--out", default=protocol.RESULTS)
    args = ap.parse_args()

    tr, meta = load([trace_path(args.model, WARM), trace_path(args.model, SCORE)], heuristic=True)
    E, k, L = meta["num_experts"], meta["topk"], meta["num_moe_layers"]
    n_warm = len(np.load(trace_path(args.model, WARM))["token_id"])
    G.update(tk=np.ascontiguousarray(tr["topk"].astype(np.uint8)), rk=np.ascontiguousarray(tr["topk_ranked"].astype(np.uint8)),
             tok=np.ascontiguousarray(tr["token_id"].astype(np.int32)), seq=np.ascontiguousarray(tr["seq_id"].astype(np.int32)),
             xf=tr["xlayer_full"], L=L, E=E, k=k, n_warm=n_warm)
    jobs = [(d, mask) for d in LEADS for mask in (ALL, TABLES)]
    lib()                                               # compile the C predictor here, before the worker processes load it
    with get_context("fork").Pool(min(args.workers, len(jobs))) as pool:
        res = pool.map(run_lead, jobs, chunksize=1)
    tk, phase = G["tk"][n_warm:], tr["phase"][n_warm:]
    P = {"tables": np.stack([r["out"] for r in res if r["mask"] == ALL], axis=2), "tables_only": np.stack([r["out"] for r in res if r["mask"] == TABLES], axis=2)}
    scores = {nm: metrics.score_file(P[nm], LEADS, tk, phase, k) for nm in P}
    size = next(r["size"] for r in res if r["d"] == LEADS[0] and r["mask"] == ALL)
    print(f"model={meta['model']} tokens={len(tk)} decode={int((phase == 1).sum())} layers={L} experts={E} k={k}")
    print(f"state per lead: tables {size['tables_mb']:.2f} MB, tables of the first d layers {size['early_mb']:.2f} MB, combiner {size['combiner_mb']:.2f} MB")
    for part, lab in (("all", "all layers"), ("late", "layers T >= d")):
        print(f"accuracy on decode tokens, {lab}")
        print(f"{'d':>3} | {'tables':>6} {'tables + heuristic':>18}")
        for d in LEADS:
            print(f"{d:>3} | {scores['tables_only'][d][part]['acc_k']:6.3f} {scores['tables'][d][part]['acc_k']:18.3f}")
    os.makedirs(args.out, exist_ok=True)
    short = protocol.short(args.model)
    json.dump(dict(model=meta["model"], warm=WARM, score=SCORE, leads=list(LEADS), size=size, scores=scores),
              open(os.path.join(args.out, f"fast_{short}__{SCORE}_warm.json"), "w"), indent=1)
    path = os.path.join(ROOT, "traces", "predictions", f"{short}__{SCORE}__")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path + "warm.npz", leads=np.array(LEADS), tables=P["tables"])
    np.savez(path + "heuristic.npz", leads=np.array(HOBBIT_LEADS), gate=gate_file(tr["xlayer_full"][n_warm:], HOBBIT_LEADS, L))
    print(f"saved {path}warm.npz and {path}heuristic.npz")


if __name__ == "__main__":
    main()
