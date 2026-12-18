"""Prediction accuracy.

pred [N, L, m] uint8: ranked predictions for each (token, layer), best first, 255 = no prediction.
tk   [N, L, k] true experts.
acc_k = |top-k predicted ∩ true| / k, the mean over the selected lookups (decode tokens, and the layers given).
A lookup without a prediction counts as a miss.
"""
import numpy as np


def score(pred, tk, sel, k):
    """sel: boolean [N, L] of lookups to score."""
    N, L, m = pred.shape
    hit = np.zeros((N, L, m), dtype=bool)
    for j in range(tk.shape[-1]):
        hit |= pred == tk[..., j:j + 1]
    hit &= (pred[..., 0] != 255)[..., None]
    n = max(int(sel.sum()), 1)
    return dict(n=int(sel.sum()), acc_k=float(hit[..., :k].sum(-1)[sel].sum() / (n * k)))


def score_file(P, leads, tk, phase, k, early=False):
    """P [N, L, leads, m]. Returns {d: {"all": accuracy on all layers, "late": on the layers T >= d}} over decode tokens;
    with early=True also "early": the first d layers of a token (T < d)."""
    N, L = tk.shape[:2]
    dec = (phase == 1)[:, None] & np.ones((1, L), dtype=bool)
    res = {}
    for i, d in enumerate(leads):
        late = np.arange(L)[None, :] >= d
        res[int(d)] = dict(late=score(P[:, :, i], tk, dec & late, k), all=score(P[:, :, i], tk, dec, k))
        if early: res[int(d)]["early"] = score(P[:, :, i], tk, dec & ~late, k)
    return res
