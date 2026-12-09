"""Prediction-accuracy metrics in every definition the three papers use (plan.md section 6).

pred [N, L, m] uint8: ranked predictions for each (token, layer), best first, 255 = no prediction.
tk   [N, L, k] true experts; rk [N, L, k] true experts best first.
All metrics are means over the selected lookups (decode tokens by default, and the layers given).
  acc_k      |top-k predicted ∩ true| / k      ours recall@k = ProMoE "accuracy" = our reading of Fate's top-k figure
  acc_2k     |top-2k predicted ∩ true| / k     prefetch 2k
  fate_p75   |top quarter of experts ∩ true| / k   Fate: fetch every expert above the 75th percentile of scores
  hobbit_a   predicted top-1 == true top-1     HOBBIT "top-1 accuracy", reading (a)
  hobbit_b   predicted top-1 in true top-k     reading (b)
A lookup without a prediction counts as a miss.
"""
import numpy as np


def score(pred, tk, rk, sel, k, E):
    """sel: boolean [N, L] of lookups to score."""
    N, L, m = pred.shape
    hit = np.zeros((N, L, m), dtype=bool)
    for j in range(tk.shape[-1]):
        hit |= pred == tk[..., j:j + 1]
    valid = pred[..., 0] != 255
    hit &= valid[..., None]
    n = max(int(sel.sum()), 1)
    q = max(1, int(round(E / 4)))
    out = dict(n=int(sel.sum()), coverage=float((valid & sel).sum() / n))
    out["acc_k"] = float(hit[..., :k].sum(-1)[sel].sum() / (n * k))
    out["acc_2k"] = float(hit[..., :min(2 * k, m)].sum(-1)[sel].sum() / (n * k)) if m >= min(2 * k, E) else None
    out["fate_p75"] = float(hit[..., :q].sum(-1)[sel].sum() / (n * k)) if m >= q else None
    out["hobbit_a"] = float(((pred[..., 0] == rk[..., 0]) & valid)[sel].sum() / n)
    out["hobbit_b"] = float(hit[..., 0][sel].sum() / n)
    return out


def score_dump(P, horizons, tk, rk, phase, k, E, by=None):
    """P [N, L, H, m]. Returns {d: {"late": metrics on layers T >= d, "all": metrics on all layers}} over decode
    tokens; `by` (optional [N] array of labels) adds per-label metrics on all layers."""
    N, L = tk.shape[:2]
    dec = (phase == 1)[:, None] & np.ones((1, L), dtype=bool)
    res = {}
    for hi, d in enumerate(horizons):
        late = dec & (np.arange(L)[None, :] >= d)
        r = dict(late=score(P[:, :, hi], tk, rk, late, k, E), all=score(P[:, :, hi], tk, rk, dec, k, E))
        if by is not None:
            r["by"] = {str(b): score(P[:, :, hi], tk, rk, dec & (by == b)[:, None], k, E) for b in np.unique(by)}
        res[int(d)] = r
    return res
