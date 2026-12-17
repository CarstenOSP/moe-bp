# Offline test: does a cross-boundary pair table (experts of token n-1 at layer L+T-d -> experts of token n at layer T)
# raise accuracy on the layers predicted across the token boundary (T < d)?  Same replay as predictors/fast.py
# (warm on train, score promoe, 2^13 / 2^11 rows, lr 0.05 / 0.02, 3-bit counters), with a scratch build of the predictor.
import ctypes, json, os, sys, numpy as np
from multiprocessing import get_context
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT + "/analysis"); sys.path.insert(0, ROOT + "/eval")
from headroom import load, truth, ranked
MAXE, MAXK, NV = 128, 16, 7
class Inputs(ctypes.Structure):
    _fields_ = [("tok", ctypes.c_int), ("prev_tok", ctypes.c_int), ("pprev_tok", ctypes.c_int), ("has_prev", ctypes.c_int),
                ("src", ctypes.c_uint8 * MAXK), ("prev_set", ctypes.c_uint8 * MAXK), ("xsrc", ctypes.c_uint8 * MAXK), ("has_heur", ctypes.c_int), ("heur", ctypes.c_float * MAXE)]
def lib():
    C = ctypes.CDLL(HERE + "/libfastpred_xb.so")
    C.pred_new.restype = ctypes.c_void_p; C.pred_new.argtypes = [ctypes.c_int] * 6 + [ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int]
    C.pred_free.argtypes = [ctypes.c_void_p]; C.pred_set_emask.argtypes = [ctypes.c_void_p, ctypes.c_int]
    C.pred_run.argtypes = [ctypes.c_void_p, ctypes.c_long] + [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_int]
    assert C.pred_sizeof_inputs() == ctypes.sizeof(Inputs)
    return C
G = {}
def run(job):
    d, emask = job
    C = lib(); L, E, k, m = G["L"], G["E"], G["k"], G["m"]
    p = C.pred_new(L, E, k, d, 13, 11, 0.05, 0.02, 7, (1 << (NV + 1)) - 1); C.pred_set_emask(p, emask)
    xf = G["xf"]
    heur = np.ascontiguousarray(xf[:, :, d - 1, :]).view(np.uint16) if (xf is not None and d <= xf.shape[2]) else None
    N = len(G["tok"]); out = np.empty((N, L, m), dtype=np.uint8)
    C.pred_run(p, N, G["tk"].ctypes.data, G["rk"].ctypes.data, G["tok"].ctypes.data, G["seq"].ctypes.data, heur.ctypes.data if heur is not None else None, out.ctypes.data, m, 1)
    C.pred_free(p)
    return d, emask, out[G["n_warm"]:, :, :G["k"]].copy()
NAMES = {7: "current 3 inputs", 15: "3 inputs + cross-boundary", 8: "cross-boundary alone", 4: "prev-experts-at-T alone"}
res = {}
for short in ["OLMoE-1B-7B-0924-Instruct", "Qwen1.5-MoE-A2.7B-Chat", "DeepSeek-V2-Lite-Chat"]:
    paths = [f"{ROOT}/traces/{short}__train.npz", f"{ROOT}/traces/{short}__promoe.npz"]
    tr, meta = load(paths, extra=("xlayer_full",)); E, k, L = meta["num_experts"], meta["topk"], meta["num_moe_layers"]
    n_warm = len(np.load(paths[0])["token_id"])
    G.update(tk=np.ascontiguousarray(truth(tr, k).astype(np.uint8)), rk=np.ascontiguousarray(ranked(tr, k).astype(np.uint8)), tok=np.ascontiguousarray(tr["token_id"].astype(np.int32)),
             seq=np.ascontiguousarray(tr["seq_id"].astype(np.int32)), xf=tr.get("xlayer_full"), L=L, E=E, k=k, m=min(16, E), n_warm=n_warm)
    hs = [d for d in (1, 2, 4, 8, 12, 16) if d <= L]
    with get_context("fork").Pool(8) as pool: outs = pool.map(run, [(d, em) for d in hs for em in (7, 15, 8, 4)], chunksize=1)
    tk = G["tk"][n_warm:].astype(np.int64); dec = tr["phase"][n_warm:] == 1; N = len(tk)
    T_ = np.zeros((N, L, E), bool); np.put_along_axis(T_, tk, True, 2)
    dump = np.load(f"{ROOT}/traces/predictions/{short}__promoe__warm.npz"); dh = dump["horizons"].tolist()
    print(f"\n== {short}  L={L} E={E} k={k}  scored tokens {N} (decode {int(dec.sum())})", flush=True)
    for d, em, o in outs:
        o = o.astype(np.int64); valid = o != 255
        hit = (np.take_along_axis(T_, np.where(valid, o, 0), 2) & valid)[dec]            # [n, L, k]
        per_layer = hit.sum((0, 2)) / (dec.sum() * k); cross = np.arange(L) < d
        same_as_dump = ""
        if em == 7:
            ref = dump["tables"][:, :, dh.index(d), :k]
            same_as_dump = f"   [top-k lists identical to the dump used in the timed runs on {np.mean((ref == o).all(2)):.4f} of (token, layer)]"
        res[f"{short}|{d}|{em}"] = dict(cross=float(per_layer[cross].mean()), all=float(per_layer.mean()), per_layer=per_layer.round(4).tolist())
        print(f"d={d:2d} {NAMES[em]:26s} cross-token layers ({int(cross.sum()):2d}) {per_layer[cross].mean():.3f}   all layers {per_layer.mean():.3f}{same_as_dump}", flush=True)
json.dump(res, open(HERE + "/xb.json", "w"))
