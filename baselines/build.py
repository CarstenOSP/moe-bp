"""The other systems' predictors at trace level (plan.md WP-C). All write the dump format the replay and the
runtime read, and are scored with predictors/metrics.py.

  mlp           ProMoE: one two-layer MLP per (target layer, lookahead), about 2 M parameters each, trained
                offline on the training split's traces (9:1 split by sequence) to map the hidden state at layer
                T-d (the router input) to the experts of layer T. d=1 is ProMoE's "layer-wise" predictor, d=2
                its "stride" variant. The paper does not give widths, activation or loss; here: Linear(h, w) ->
                ReLU -> Linear(w, E), w = 2e6 / (h + E), inputs scaled to unit RMS, binary cross-entropy against
                the true set, Adam.
  eap           Fate's baseline (expert activation path): statistics from the training split, frozen. For each
                (target layer T, source expert s at layer T-d) the counts of experts used at layer T; a token's
                prediction sums the rows of its source experts.
  eap_online    the same table learned online with saturating counters (our pairwise vote table alone).
  moe_infinity  MoE-Infinity: request-level expert activation matrices (EAM, L x E token counts). The collection
                holds one EAM per training sequence. Before each token, the running EAM of the current request is
                matched to the collection by cosine similarity; the 4 best matches are row-normalised and summed,
                and each layer's experts are ranked by that sum. The prediction for every layer is available before the token starts, so
                the dump holds the same ranking at every lookahead.
The cross-layer gate (Fate, HOBBIT) is written by predictors/fast.py (array `gate`).

  python baselines/build.py --model ds-moe-16b
writes traces/predictions/<model>__<set>__baselines.npz for every test set and
<results>/baselines_<model>.json (scores, MLP training log, sizes).
"""
import argparse, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("analysis", "eval", "predictors"): sys.path.insert(0, os.path.join(ROOT, d_))
from headroom import load, truth, ranked  # noqa: E402
import metrics, protocol, fast  # noqa: E402


def hidden(model, set_name, N, L, h):
    path = os.path.join(ROOT, "traces", "hidden", f"{protocol.MODELS[model]['id'].split('/')[-1]}__{set_name}.f16")
    return np.memmap(path, dtype=np.float16, mode="r", shape=(N, L, h))


class LayerMLPs(torch.nn.Module):
    """One two-layer MLP per target layer, evaluated together."""
    def __init__(self, n, h, w, E):
        super().__init__()
        self.W1 = torch.nn.Parameter(torch.randn(n, w, h) * (2.0 / h) ** 0.5); self.b1 = torch.nn.Parameter(torch.zeros(n, w))
        self.W2 = torch.nn.Parameter(torch.randn(n, E, w) * (1.0 / w) ** 0.5); self.b2 = torch.nn.Parameter(torch.zeros(n, E))

    def forward(self, x):                                   # x [B, n, h] -> [B, n, E]
        x = x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)
        z = torch.relu(torch.einsum("bnh,nwh->bnw", x, self.W1) + self.b1)
        return torch.einsum("bnw,new->bne", z, self.W2) + self.b2


def train_mlp(Xh, tk, seq, d, L, E, k, h, epochs, device, seed=0):
    """Xh [N, L, h] float16 memmap, tk [N, L, k]. Returns (model, log). 9:1 split by sequence."""
    g = torch.Generator().manual_seed(seed)
    seqs = np.unique(seq); perm = torch.randperm(len(seqs), generator=g).numpy()
    ev = set(seqs[perm[:max(1, len(seqs) // 10)]].tolist())
    is_ev = np.array([s in ev for s in seq])
    tr_idx = np.where(~is_ev)[0]; ev_idx = np.where(is_ev)[0]
    n = L - d; w = int(round(2e6 / (h + E)))
    net = LayerMLPs(n, h, w, E).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    steps = epochs * (len(tr_idx) // 256 + 1); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    Y = torch.zeros(len(tk), n, E, dtype=torch.bool)
    Y.scatter_(2, torch.from_numpy(tk[:, d:].astype(np.int64)), True)
    t0 = time.time(); log = []

    def acc(idx):
        net.eval(); hit = 0; tot = 0
        with torch.no_grad():
            for i in range(0, len(idx), 1024):
                j = np.sort(idx[i:i + 1024])
                x = torch.from_numpy(np.ascontiguousarray(Xh[j, :n])).to(device).float()
                top = net(x).topk(k, -1).indices.cpu()
                hit += Y[j].gather(2, top).sum().item(); tot += len(j) * n * k
        net.train(); return hit / max(tot, 1)

    for ep in range(epochs):
        p = tr_idx[torch.randperm(len(tr_idx), generator=g).numpy()]
        for i in range(0, len(p), 256):
            j = np.sort(p[i:i + 256])
            x = torch.from_numpy(np.ascontiguousarray(Xh[j, :n])).to(device).float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x), Y[j].to(device).float())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        log.append(dict(epoch=ep + 1, loss=float(loss), train_acc=acc(tr_idx[:4096]), eval_acc=acc(ev_idx), seconds=time.time() - t0))
        print(f"    mlp d={d} epoch {ep + 1}/{epochs} loss {log[-1]['loss']:.4f} train {log[-1]['train_acc']:.3f} eval(10% split) {log[-1]['eval_acc']:.3f} {log[-1]['seconds']:.0f}s", flush=True)
    return net, dict(d=d, width=w, params_per_layer=int(w * h + w + E * w + E), n_train_tokens=int(len(tr_idx)), n_eval_tokens=int(len(ev_idx)), epochs=log)


def mlp_predict(net, Xh, d, L, m, device):
    N = Xh.shape[0]; n = L - d
    out = np.full((N, L, m), 255, dtype=np.uint8)
    net.eval()
    with torch.no_grad():
        for i in range(0, N, 1024):
            x = torch.from_numpy(np.ascontiguousarray(Xh[i:i + 1024, :n])).to(device).float()
            out[i:i + 1024, d:] = net(x).topk(m, -1).indices.cpu().numpy()
    return out


def eap_counts(tk, d, L, E):
    """[L, E, E] counts: source expert at layer T-d -> experts at layer T (row T; rows T < d stay empty)."""
    M = np.zeros((L, E, E), dtype=np.float64); k = tk.shape[-1]
    for T in range(d, L):
        s = np.repeat(tk[:, T - d], k, axis=1).ravel(); t = np.tile(tk[:, T], (1, k)).ravel()
        np.add.at(M[T], (s, t), 1.0)
    return M


def eap_predict(M, tk, d, L, E, m):
    N = len(tk); out = np.full((N, L, m), 255, dtype=np.uint8)
    Mn = M / np.maximum(M.sum(-1, keepdims=True), 1.0)
    for T in range(d, L):
        sc = Mn[T][tk[:, T - d]].sum(1)                     # [N, E]
        out[:, T] = np.argsort(-sc, axis=-1, kind="stable")[:, :m]
    return out


def eam_collection(tk, seq, L, E):
    out = []
    for s in np.unique(seq):
        a = np.zeros((L, E)); t = tk[seq == s]
        for T in range(L): a[T] = np.bincount(t[:, T].ravel(), minlength=E)
        out.append(a)
    return np.stack(out)


def moe_infinity_predict(C, tk, seq, L, E, m, K=4):
    """C [S, L, E] collection. Prediction for token n uses the request's EAM over its tokens before n: the K most
    similar stored EAMs (cosine) are row-normalised and summed, and each layer's experts are ranked by the sum.
    K = 4 was the best of 1 / 4 / 16 / 64 in a leave-one-out test on deepseek-moe-16b-chat's training split
    (0.178 / 0.187 / 0.186 / 0.170; the running request's own counts give 0.200, global popularity 0.123)."""
    N = len(tk); out = np.full((N, L, m), 255, dtype=np.uint8)
    Cf = C.reshape(len(C), -1); Cn = (Cf / np.maximum(np.linalg.norm(Cf, axis=1, keepdims=True), 1e-9)).astype(np.float32)
    Cr = (C / np.maximum(C.sum(-1, keepdims=True), 1.0)).astype(np.float32)
    K = min(K, len(C))
    for s in np.unique(seq):
        idx = np.where(seq == s)[0]
        oh = np.zeros((len(idx), L, E), dtype=np.float32)
        np.put_along_axis(oh, tk[idx], 1.0, axis=2)
        run = np.cumsum(oh, axis=0) - oh                     # EAM of the tokens before each token
        best = np.argsort(-(run.reshape(len(idx), -1) @ Cn.T), axis=1)[:, :K]
        for i in range(0, len(idx), 256):
            sc = Cr[best[i:i + 256]].sum(1)                  # [n, L, E]
            out[idx[i:i + 256]] = np.argsort(-sc, axis=-1, kind="stable")[..., :m]
        out[idx[0]] = 255                                    # the first token of a request has nothing to match
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ds-moe-16b")
    ap.add_argument("--sets", nargs="+", default=protocol.TEST_SETS)
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 3, 4, 6, 8, 12, 16])
    ap.add_argument("--mlp-horizons", nargs="+", type=int, default=[1, 2, 4, 8, 12, 16])
    ap.add_argument("--suffix", default="", help="suffix for the output files (supplementary runs)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default=protocol.RESULTS)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tr, meta = load([fast.trace_path(args.model, "train")])
    E, k, L, h = meta["num_experts"], meta["topk"], meta["num_moe_layers"], meta["hidden_size"]
    m = min(16, E); horizons = [d for d in args.horizons if d < L]
    tk = truth(tr, k); seq = tr["seq_id"]; N = len(seq)
    short = meta["model"].split("/")[-1]
    print(f"model={meta['model']} train tokens={N} sequences={len(np.unique(seq))} layers={L} experts={E} k={k} hidden={h}")
    report = dict(model=meta["model"], horizons=horizons, mlp=[], scores={})
    # ---- fit on the training split
    Xh = hidden(args.model, "train", N, L, h)
    nets = {}
    for d in args.mlp_horizons:
        if d >= L: continue
        nets[d], lg = train_mlp(Xh, tk, seq, d, L, E, k, h, args.epochs, args.device); report["mlp"].append(lg)
    eap = {d: eap_counts(tk, d, L, E) for d in horizons}
    C = eam_collection(tk, seq, L, E)
    report["sizes"] = dict(mlp_mb_per_lookahead=report["mlp"][0]["params_per_layer"] * (L - 1) * 4 / 1e6 if report["mlp"] else None,
                           eap_mb_per_lookahead=L * E * E * 4 / 1e6, eam_collection_mb=C.size * 4 / 1e6, eam_sequences=len(C))
    del Xh
    # ---- predict on every test set
    C_lib = fast.lib()
    for s in args.sets:
        ts, mt = load([fast.trace_path(args.model, s)])
        tks, rks, seqs_, ph = truth(ts, k), ranked(ts, k), ts["seq_id"], ts["phase"]
        Ns = len(seqs_)
        P = {nm: np.full((Ns, L, len(horizons), m), 255, dtype=np.uint8) for nm in ("mlp", "eap", "eap_online", "moe_infinity")}
        Xs = hidden(args.model, s, Ns, L, h) if mt.get("hidden") else None
        mi = moe_infinity_predict(C, tks, seqs_, L, E, m)
        # eap_online: the pairwise vote table alone, warmed on the training split
        tka = np.ascontiguousarray(np.concatenate([tk, tks]).astype(np.uint8)); rka = np.ascontiguousarray(np.concatenate([ranked(tr, k), rks]).astype(np.uint8))
        toka = np.ascontiguousarray(np.concatenate([tr["token_id"], ts["token_id"]]).astype(np.int32))
        seqa = np.ascontiguousarray(np.concatenate([seq, seqs_ + seq.max() + 1]).astype(np.int32))
        for hi, d in enumerate(horizons):
            P["eap"][:, :, hi] = eap_predict(eap[d], tks, d, L, E, m)
            P["moe_infinity"][:, :, hi] = mi
            if d in nets and Xs is not None: P["mlp"][:, :, hi] = mlp_predict(nets[d], Xs, d, L, m, args.device)
            p = C_lib.pred_new(L, E, k, d, 4, 4, 0.05, 0.02, 7, 1)
            o = np.empty((len(toka), L, m), dtype=np.uint8)
            C_lib.pred_run(p, len(toka), tka.ctypes.data, rka.ctypes.data, toka.ctypes.data, seqa.ctypes.data, None, o.ctypes.data, m, 1)
            C_lib.pred_free(p)
            o = o[N:]; o[:, :d] = 255                        # EAP has no early-layer predictor
            P["eap_online"][:, :, hi] = o
        report["scores"][s] = {nm: metrics.score_dump(P[nm], horizons, tks, rks, ph, k, E) for nm in P}
        path = os.path.join(ROOT, "traces", "predictions", f"{short}__{s}__baselines{args.suffix}.npz")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, horizons=np.array(horizons), seq_id=seqs_, phase=ph, **P)
        sc = report["scores"][s]
        print(f"  {s:13s} acc@k on layers T>=d  " + "  ".join(f"{nm} " + "/".join(f"{sc[nm][d]['late']['acc_k']:.3f}" for d in horizons if d in (1, 2, 4, 8)) for nm in P) + "   (d=1/2/4/8)")
    json.dump(report, open(os.path.join(args.out, f"baselines_{short}{args.suffix}.json"), "w"), indent=1)
    print(f"saved {args.out}/baselines_{short}{args.suffix}.json")


if __name__ == "__main__":
    main()
