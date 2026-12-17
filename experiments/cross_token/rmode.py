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
                ("src", ctypes.c_uint8 * MAXK), ("prev_set", ctypes.c_uint8 * MAXK), ("gtok", ctypes.c_int), ("xsrc", ctypes.c_uint8 * MAXK), ("has_heur", ctypes.c_int), ("heur", ctypes.c_float * MAXE)]
def lib():
    C = ctypes.CDLL(HERE + "/libfastpred_r.so")
    C.pred_new.restype = ctypes.c_void_p; C.pred_new.argtypes = [ctypes.c_int] * 6 + [ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int]
    C.pred_free.argtypes = [ctypes.c_void_p]; C.pred_set_emask.argtypes = [ctypes.c_void_p, ctypes.c_int]; C.pred_set_guess.argtypes = [ctypes.c_void_p, ctypes.c_void_p]; C.pred_set_rmode.argtypes = [ctypes.c_int, ctypes.c_int]
    C.pred_run.argtypes = [ctypes.c_void_p, ctypes.c_long] + [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_int]
    assert C.pred_sizeof_inputs() == ctypes.sizeof(Inputs)
    return C
G = {}
def run(job):
    d, emask, gname, rm, thr = job
    C = lib(); C.pred_set_rmode(rm, thr); L, E, k, m = G["L"], G["E"], G["k"], G["m"]
    p = C.pred_new(L, E, k, d, 13, 11, 0.05, 0.02, 7, (1 << (NV + 1)) - 1); C.pred_set_emask(p, emask)
    if gname: C.pred_set_guess(p, G[gname].ctypes.data)
    xf = G["xf"]
    heur = np.ascontiguousarray(xf[:, :, d - 1, :]).view(np.uint16) if (xf is not None and d <= xf.shape[2]) else None
    N = len(G["tok"]); out = np.empty((N, L, m), dtype=np.uint8)
    C.pred_run(p, N, G["tk"].ctypes.data, G["rk"].ctypes.data, G["tok"].ctypes.data, G["seq"].ctypes.data, heur.ctypes.data if heur is not None else None, out.ctypes.data, m, 1)
    C.pred_free(p)
    return d, (emask, gname, rm, thr), out[G["n_warm"]:, :, :G["k"]].copy()
RM = [(0, 0), (1, 2), (1, 4), (2, 0), (3, 2)]
RN = {(0, 0): "always take over (current)", (1, 2): "keep confident rows (>=2)", (1, 4): "keep confident rows (>=4)", (2, 0): "two candidate rows", (3, 2): "two rows + keep confident"}
CFG = [(7, None) + r for r in RM] + [(63, "guess") + r for r in RM]
NAMES = {c: ("current inputs" if c[0] == 7 else "guess+cross-b.") + " | " + RN[c[2:]] for c in CFG}
res = {}
for short in ["OLMoE-1B-7B-0924-Instruct", "Qwen1.5-MoE-A2.7B-Chat", "DeepSeek-V2-Lite-Chat"]:
    paths = [f"{ROOT}/traces/{short}__train.npz", f"{ROOT}/traces/{short}__promoe.npz"]
    tr, meta = load(paths, extra=("xlayer_full",)); E, k, L = meta["num_experts"], meta["topk"], meta["num_moe_layers"]
    n_warm = len(np.load(paths[0])["token_id"])
    G.update(tk=np.ascontiguousarray(truth(tr, k).astype(np.uint8)), rk=np.ascontiguousarray(ranked(tr, k).astype(np.uint8)), tok=np.ascontiguousarray(tr["token_id"].astype(np.int32)),
             seq=np.ascontiguousarray(tr["seq_id"].astype(np.int32)), xf=tr.get("xlayer_full"), L=L, E=E, k=k, m=min(16, E), n_warm=n_warm)
    hs = [1, 4, 8, 16]
    gz = np.load(f"{HERE}/guess_{short}.npz"); gs = np.concatenate([gz["train_raw"], gz["promoe_raw"]]).astype(np.int32)
    assert gs.shape == (len(G["tok"]), L)
    orc = np.repeat(np.r_[G["tok"][1:], -1].astype(np.int32)[:, None], L, 1)       # row n holds the true token n+1 at every layer
    G.update(guess=np.ascontiguousarray(gs), oracle=np.ascontiguousarray(orc))
    with get_context("fork").Pool(8) as pool: outs = pool.map(run, [(d, em, gn, rm, th) for d in hs for em, gn, rm, th in CFG], chunksize=1)
    tk = G["tk"][n_warm:].astype(np.int64); dec = tr["phase"][n_warm:] == 1; N = len(tk)
    T_ = np.zeros((N, L, E), bool); np.put_along_axis(T_, tk, True, 2)
    dump = np.load(f"{ROOT}/traces/predictions/{short}__promoe__warm.npz"); dh = dump["horizons"].tolist()
    print(f"\n== {short}  L={L} E={E} k={k}  scored tokens {N} (decode {int(dec.sum())})", flush=True)
    for d, em, o in outs:
        o = o.astype(np.int64); valid = o != 255
        hit = (np.take_along_axis(T_, np.where(valid, o, 0), 2) & valid)[dec]            # [n, L, k]
        per_layer = hit.sum((0, 2)) / (dec.sum() * k); cross = np.arange(L) < d
        same_as_dump = ""
        if em == (7, None, 0, 0):
            ref = dump["tables"][:, :, dh.index(d), :k]
            same_as_dump = f"   [top-k lists identical to the dump used in the timed runs on {np.mean((ref == o).all(2)):.4f} of (token, layer)]"
        res[f"{short}|{d}|{NAMES[em]}"] = dict(cross=float(per_layer[cross].mean()), all=float(per_layer.mean()), same=float(per_layer[~cross].mean()) if (~cross).any() else None, per_layer=per_layer.round(4).tolist())
        print(f"d={d:2d} {NAMES[em]:44s} cross {per_layer[cross].mean():.3f}  same {(per_layer[~cross].mean() if (~cross).any() else float("nan")):.3f}  all {per_layer.mean():.3f}{same_as_dump}", flush=True)
json.dump(res, open(HERE + "/rmode.json", "w"))
