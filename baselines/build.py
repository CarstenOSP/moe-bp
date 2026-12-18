"""ProMoE's MLP predictor, trained on the training set's trace. Writes its predictions for the test set.

  mlp   one two-layer MLP per (target layer, lead), about 2 M parameters each, trained on the training set's trace
        (9:1 split by sequence) to map the hidden state at layer T-d (the router input) to the experts of layer T.
        The ProMoE paper does not give widths, activation or loss; here: Linear(h, w) -> ReLU -> Linear(w, E),
        w = 2e6 / (h + E), inputs scaled to unit RMS, binary cross-entropy against the true set, Adam, 10 epochs.

  python baselines/build.py --model olmoe-instruct --device cuda:0 --leads 1
      the MLP of the timed runs (lead 1, as ProMoE uses it): traces/predictions/<model>__promoe__baselines.npz
  python baselines/build.py --model olmoe-instruct --device cuda:0 --leads 1 2 4 8 --suffix _mlp8
      the MLPs of the accuracy figure: traces/predictions/<model>__promoe__baselines_mlp8.npz
Each file holds `mlp` [N, L, leads, m]: the m best experts per token, layer and lead, best first (255 = no
prediction: the first d layers of a token).
"""
import argparse, os, sys, time
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("eval", "predictors"): sys.path.insert(0, os.path.join(ROOT, d_))
from trace_io import load  # noqa: E402
import protocol, fast  # noqa: E402

EPOCHS = 10


def hidden(model, set_name, N, L, h):
    """The recorded router inputs of a set, [N, L, h] float16."""
    return np.memmap(os.path.join(ROOT, "traces", "hidden", f"{protocol.short(model)}__{set_name}.f16"), dtype=np.float16, mode="r", shape=(N, L, h))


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


def train_mlp(Xh, tk, seq, d, L, E, k, h, device, seed=0):
    """Xh [N, L, h] float16 memmap, tk [N, L, k]. Returns the MLPs for lead d (target layers d .. L-1). 9:1 split by sequence."""
    g = torch.Generator().manual_seed(seed)
    seqs = np.unique(seq); perm = torch.randperm(len(seqs), generator=g).numpy()
    ev = set(seqs[perm[:max(1, len(seqs) // 10)]].tolist())
    is_ev = np.array([s in ev for s in seq])
    tr_idx = np.where(~is_ev)[0]; ev_idx = np.where(is_ev)[0]
    n = L - d; w = int(round(2e6 / (h + E)))
    net = LayerMLPs(n, h, w, E).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    steps = EPOCHS * (len(tr_idx) // 256 + 1); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    Y = torch.zeros(len(tk), n, E, dtype=torch.bool)
    Y.scatter_(2, torch.from_numpy(tk[:, d:].astype(np.int64)), True)
    t0 = time.time()

    def acc(idx):
        net.eval(); hit = 0; tot = 0
        with torch.no_grad():
            for i in range(0, len(idx), 1024):
                j = np.sort(idx[i:i + 1024])
                x = torch.from_numpy(np.ascontiguousarray(Xh[j, :n])).to(device).float()
                top = net(x).topk(k, -1).indices.cpu()
                hit += Y[j].gather(2, top).sum().item(); tot += len(j) * n * k
        net.train(); return hit / max(tot, 1)

    for ep in range(EPOCHS):
        p = tr_idx[torch.randperm(len(tr_idx), generator=g).numpy()]
        for i in range(0, len(p), 256):
            j = np.sort(p[i:i + 256])
            x = torch.from_numpy(np.ascontiguousarray(Xh[j, :n])).to(device).float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x), Y[j].to(device).float())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        print(f"    mlp d={d} epoch {ep + 1}/{EPOCHS} loss {loss.item():.4f} train {acc(tr_idx[:4096]):.3f} eval(10% split) {acc(ev_idx):.3f} {time.time() - t0:.0f}s", flush=True)
    return net


def mlp_predict(net, Xh, d, L, m, device):
    N = Xh.shape[0]; n = L - d
    out = np.full((N, L, m), 255, dtype=np.uint8)
    net.eval()
    with torch.no_grad():
        for i in range(0, N, 1024):
            x = torch.from_numpy(np.ascontiguousarray(Xh[i:i + 1024, :n])).to(device).float()
            out[i:i + 1024, d:] = net(x).topk(m, -1).indices.cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="a name from eval/protocol.py MODELS")
    ap.add_argument("--leads", nargs="+", type=int, required=True, help="leads an MLP is trained for: 1 for the timed runs, 1 2 4 8 for the accuracy figure")
    ap.add_argument("--suffix", default="", help="suffix of the prediction file's name")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tr, meta = load([fast.trace_path(args.model, fast.WARM)])
    E, k, L, h = meta["num_experts"], meta["topk"], meta["num_moe_layers"], meta["hidden_size"]
    tk = tr["topk"].astype(np.int64); seq = tr["seq_id"]; N = len(seq)
    print(f"model={meta['model']} train tokens={N} sequences={len(np.unique(seq))} layers={L} experts={E} k={k} hidden={h}")
    Xh = hidden(args.model, fast.WARM, N, L, h)
    nets = [train_mlp(Xh, tk, seq, d, L, E, k, h, args.device) for d in args.leads]
    del Xh
    Ns = len(load([fast.trace_path(args.model, fast.SCORE)])[0]["seq_id"])
    Xs = hidden(args.model, fast.SCORE, Ns, L, h)
    P = np.stack([mlp_predict(net, Xs, d, L, fast.M, args.device) for net, d in zip(nets, args.leads)], axis=2)
    path = os.path.join(ROOT, "traces", "predictions", f"{protocol.short(args.model)}__{fast.SCORE}__baselines{args.suffix}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, leads=np.array(args.leads), mlp=P)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
