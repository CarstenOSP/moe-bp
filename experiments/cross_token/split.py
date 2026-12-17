# Accuracy of each predictor by lead, split into target layers predicted across the token boundary (T < d)
# and within the token (T >= d). Accuracy = share of the true top-k experts found in the first k predictions.
import numpy as np, sys, json
import os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "traces")
out = {}
for s in ["OLMoE-1B-7B-0924-Instruct", "Qwen1.5-MoE-A2.7B-Chat", "DeepSeek-V2-Lite-Chat"]:
    z = np.load(f"{R}/{s}__promoe.npz"); tk = z["topk"]; N, L, k = tk.shape; phase = z["phase"]
    E = int(tk.max()) + 1
    truth = np.zeros((N, L, E), bool); np.put_along_axis(truth, tk.astype(np.int64), True, 2)
    w = np.load(f"{R}/predictions/{s}__promoe__warm.npz"); b = np.load(f"{R}/predictions/{s}__promoe__baselines.npz")
    print(f"\n== {s}  L={L} E={E} k={k} rows={N}  phase values {np.unique(phase, return_counts=True)}")
    for name, d_, arr in [("ours", w, "tables"), ("tables only", w, "tables_only"), ("gate", w, "gate"), ("mlp", b, "mlp")]:
        hs = d_["horizons"].tolist(); P = d_[arr]
        for sel_name, sel in [("all", np.ones(N, bool)), ("decode", phase == np.unique(phase).max())]:
            for d in (1, 2, 4, 8, 12, 16):
                if d not in hs: continue
                p = P[sel][:, :, hs.index(d), :k].astype(np.int64)           # [n, L, k]
                valid = p != 255
                hit = np.take_along_axis(truth[sel], np.where(valid, p, 0), 2) & valid   # [n, L, k]
                per_layer = hit.sum((0, 2)) / (sel.sum() * k)                # recall per target layer, missing predictions count as misses
                has = valid.any(2).mean(0)                                   # share of rows with any prediction, per layer
                cross = np.arange(L) < d
                f = lambda m: float(per_layer[m].mean()) if m.any() else float("nan")
                out[(s, name, sel_name, d)] = (f(np.ones(L, bool)), f(cross), f(~cross), float(has[cross].mean()) if cross.any() else float("nan"), per_layer.round(3).tolist())
                print(f"{name:12s} {sel_name:6s} d={d:2d}  all {f(np.ones(L,bool)):.3f}  cross-token (T<d, {cross.sum():2d} layers) {f(cross):.3f} [predicted on {has[cross].mean():.2f} of rows]  same-token ({(~cross).sum():2d} layers) {f(~cross):.3f}")
json.dump({"|".join(map(str, k_)): v for k_, v in out.items()}, open(sys.argv[1], "w"))
