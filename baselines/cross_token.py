"""The heuristic (Fate / HOBBIT) and ProMoE's MLP extended across token boundaries.

Both predict layer T from the router input of layer T-d, so for the first d layers of a token (T < d) they have no input
inside the token. Here those layers are predicted from the previous token of the same sequence: the source is its router
input at layer L+T-d, i.e. still d layers earlier in execution order.

  heuristic   layer T's router applied to that hidden state (router weights are read from the model checkpoint in the
              local Hugging Face cache; for T >= d the same product is checked against the trace's stored gate output).
  mlp         one MLP per (target layer T < d, lead d) with the architecture, loss and schedule of baselines/build.py,
              trained on the training split on pairs (previous token's layer L+T-d, this token's experts at layer T).
              Two variants: trained on all tokens, and trained only on pairs whose target token was generated.

The layers T >= d are copied unchanged: the heuristic from the trace, the MLP from the dump baselines/build.py wrote
(--suffix names it). Nothing the timed runs read is written.

  python baselines/cross_token.py --model olmoe-instruct --device cuda:0
writes traces/predictions/<model>__<set>__baselines_xt.npz and <results>/baselines_<model>_xt.json.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("analysis", "eval", "predictors", "baselines"): sys.path.insert(0, os.path.join(ROOT, d_))
from headroom import load, truth, ranked  # noqa: E402
import metrics, protocol, fast  # noqa: E402
from build import LayerMLPs, hidden  # noqa: E402


def router_weights(meta):
    """[L, E, h] float32, from the checkpoint the trace was collected with."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    snap = snapshot_download(meta["model"], revision=meta["revision"], local_files_only=True)
    idx = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
    W = []
    for nm in meta["router_names"]:
        assert nm + ".bias" not in idx, nm
        with safe_open(os.path.join(snap, idx[nm + ".weight"]), "pt") as f: W.append(f.get_tensor(nm + ".weight").float())
    return torch.stack(W)


def prev_index(seq):
    """For each token, the index of the previous token of the same sequence, or -1."""
    p = np.arange(len(seq)) - 1
    p[np.r_[True, seq[1:] != seq[:-1]]] = -1
    return p


def source(Xh, prev, j, d, L, device):
    """Router inputs of layers L-d .. L-1 of the previous tokens of j: the sources for target layers 0 .. d-1."""
    return torch.from_numpy(np.ascontiguousarray(Xh[prev[j], L - d:])).to(device).float()


def train(Xh, tk, seq, prev, use, d, L, E, k, h, epochs, device, seed=0):
    """Cross-token MLPs for lead d (target layers 0 .. d-1). `use` marks the tokens that may be targets. 9:1 split by sequence."""
    g = torch.Generator().manual_seed(seed)
    seqs = np.unique(seq); perm = torch.randperm(len(seqs), generator=g).numpy()
    ev = set(seqs[perm[:max(1, len(seqs) // 10)]].tolist())
    is_ev = np.array([s in ev for s in seq]); ok = use & (prev >= 0)
    tr_idx = np.where(ok & ~is_ev)[0]; ev_idx = np.where(ok & is_ev)[0]
    w = int(round(2e6 / (h + E)))
    net = LayerMLPs(d, h, w, E).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    steps = epochs * (len(tr_idx) // 256 + 1); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    Y = torch.zeros(len(tk), d, E, dtype=torch.bool)
    Y.scatter_(2, torch.from_numpy(tk[:, :d].astype(np.int64)), True)
    t0 = time.time(); log = []

    def acc(idx):
        net.eval(); hit = 0; tot = 0
        with torch.no_grad():
            for i in range(0, len(idx), 1024):
                j = np.sort(idx[i:i + 1024])
                top = net(source(Xh, prev, j, d, L, device)).topk(k, -1).indices.cpu()
                hit += Y[j].gather(2, top).sum().item(); tot += len(j) * d * k
        net.train(); return hit / max(tot, 1)

    for ep in range(epochs):
        p = tr_idx[torch.randperm(len(tr_idx), generator=g).numpy()]
        for i in range(0, len(p), 256):
            j = np.sort(p[i:i + 256])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(source(Xh, prev, j, d, L, device)), Y[j].to(device).float())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        log.append(dict(epoch=ep + 1, loss=float(loss), train_acc=acc(tr_idx[:4096]), eval_acc=acc(ev_idx), seconds=time.time() - t0))
    print(f"    cross-token mlp d={d} targets={len(tr_idx)} loss {log[-1]['loss']:.4f} train {log[-1]['train_acc']:.3f} eval(10% split) {log[-1]['eval_acc']:.3f} {log[-1]['seconds']:.0f}s", flush=True)
    return net, dict(d=d, width=w, n_train_tokens=int(len(tr_idx)), n_eval_tokens=int(len(ev_idx)), epochs=log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", default="promoe")
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--suffix", default="_mlp8", help="the baselines/build.py dump that holds the MLP's predictions for T >= d")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default=protocol.RESULTS)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dev = args.device

    tr, meta = load([fast.trace_path(args.model, "train")])
    E, k, L, h = meta["num_experts"], meta["topk"], meta["num_moe_layers"], meta["hidden_size"]
    m = min(16, E); short = meta["model"].split("/")[-1]; H = [d for d in args.horizons if d < L]
    tk, seq = truth(tr, k), tr["seq_id"]; N = len(seq); prev = prev_index(seq)
    Xh = hidden(args.model, "train", N, L, h)
    ts, mt = load([fast.trace_path(args.model, args.set)], extra=("xlayer_full",))
    tks, rks, seqs, ph = truth(ts, k), ranked(ts, k), ts["seq_id"], ts["phase"]; Ns = len(seqs); prevs = prev_index(seqs)
    Xs = hidden(args.model, args.set, Ns, L, h)
    W = router_weights(mt).to(dev)                                         # [L, E, h]
    print(f"model={meta['model']} train tokens={N} (generated {int((tr['phase'] == 1).sum())}) test tokens={Ns} (generated {int((ph == 1).sum())}) layers={L} experts={E} k={k}")
    report = dict(model=meta["model"], set=args.set, horizons=H, mlp=[], mlp_decode=[], check={}, scores={})

    base = np.load(os.path.join(ROOT, "traces", "predictions", f"{short}__{args.set}__baselines{args.suffix}.npz"))
    bh = [int(x) for x in base["horizons"]]
    P = {"gate_xt": fast.gate_dump(ts, H, m, L, E), "mlp_xt": np.stack([base["mlp"][:, :, bh.index(d)] for d in H], axis=2)}
    P["mlp_xt_decode"] = P["mlp_xt"].copy()
    for nm in P: assert (P[nm][:, 0, :, 0] == 255).all(), nm              # nothing predicted for the first layers yet
    has = np.where(prevs >= 0)[0]
    for hi, d in enumerate(H):
        # heuristic: the stored hidden states and the checkpoint's routers reproduce the trace's gate output for T >= d
        agree = tot = 0
        for i in range(0, Ns, 4096):
            x = torch.from_numpy(np.ascontiguousarray(Xs[i:i + 4096, :L - d])).to(dev).float()
            top = torch.einsum("blh,leh->ble", x, W[d:]).topk(k, -1).indices.sort(-1).values.cpu().numpy()
            ref = np.sort(P["gate_xt"][i:i + 4096, d:, hi, :k].astype(np.int64), -1)
            agree += (top == ref).all(-1).sum(); tot += ref.shape[0] * ref.shape[1]
        report["check"][d] = agree / tot
        for i in range(0, len(has), 4096):
            j = has[i:i + 4096]
            P["gate_xt"][j, :d, hi] = torch.einsum("blh,leh->ble", source(Xs, prevs, j, d, L, dev), W[:d]).topk(m, -1).indices.cpu().numpy()
        for nm, use, key in (("mlp_xt", np.ones(N, bool), "mlp"), ("mlp_xt_decode", tr["phase"] == 1, "mlp_decode")):
            net, lg = train(Xh, tk, seq, prev, use, d, L, E, k, h, args.epochs, dev); report[key].append(lg)
            net.eval()
            with torch.no_grad():
                for i in range(0, len(has), 1024):
                    j = has[i:i + 1024]
                    P[nm][j, :d, hi] = net(source(Xs, prevs, j, d, L, dev)).topk(m, -1).indices.cpu().numpy()
            del net
    print("  heuristic recomputed from hidden states, same top-k set as the trace on layers T>=d: " + " ".join(f"d={d}:{v:.4f}" for d, v in report["check"].items()))
    dec = (ph == 1)[:, None] & np.ones((1, L), dtype=bool)
    for nm in P:
        sc = metrics.score_dump(P[nm], H, tks, rks, ph, k, E)
        for hi, d in enumerate(H): sc[d]["early"] = metrics.score(P[nm][:, :, hi], tks, rks, dec & (np.arange(L)[None, :] < d), k, E)
        report["scores"][nm] = sc
        print(f"  {nm:14s} acc@k  " + "  ".join(f"d={d}: all {sc[d]['all']['acc_k']:.3f} T<d {sc[d]['early']['acc_k']:.3f} T>=d {sc[d]['late']['acc_k']:.3f}" for d in H))
    np.savez(os.path.join(ROOT, "traces", "predictions", f"{short}__{args.set}__baselines_xt.npz"), horizons=np.array(H), seq_id=seqs, phase=ph, **P)
    json.dump(report, open(os.path.join(args.out, f"baselines_{short}_xt.json"), "w"), indent=1)
    print(f"saved {args.out}/baselines_{short}_xt.json")


if __name__ == "__main__":
    main()
