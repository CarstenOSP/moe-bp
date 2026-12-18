"""Predictions for the timed runs. Interface used by runtime/offload.py:

    start_sequence(rt, seq_index, ids)
    at_layer(rt, li, hs, idx, w, idx_l) -> [(d, keys)]     predictions made from MoE layer li: keys (layer * E +
                                                           expert) for the layer d layers later (which may belong
                                                           to the next token)

FilePredictor replays the predictions that were computed from the trace for the prompt being run (our predictor, the
heuristic, ProMoE's MLP), or the true future routing (the perfect predictor). Decoding is greedy and the runtime is
bit-exact, so the run follows the trace token for token; the run checks this.
"""
import numpy as np


class FilePredictor:
    def __init__(self, P, file_leads, leads, m, rows, L, E, tk=None):
        """P [N, L, leads of the file, experts] ranked predictions (None with tk given = perfect). leads: the leads to
        replay. m: experts taken per prediction, or "p75" = the top quarter of a layer's experts (Fate).
        rows: seq_index -> (first row, prompt tokens)."""
        self.P, self.tk, self.rows, self.L, self.E = P, tk, rows, L, E
        self.leads = [(d, list(file_leads).index(d) if P is not None else None) for d in leads]
        self.m = max(1, int(round(E / 4))) if m == "p75" else int(m)

    def start_sequence(self, rt, seq_index, ids):
        self.a, self.T0 = self.rows[seq_index]
        self.n_rows = self.rows["n", seq_index]

    def at_layer(self, rt, li, hs, idx, w, idx_l):
        L, E, P, tk, m = self.L, self.E, self.P, self.tk, self.m
        out = []
        b = self.a + self.T0
        if hs.shape[0] > 1 or rt.dec_i < 0:                 # the prefill pass
            a = self.a
            for d, i in self.leads:
                Tt = li + d
                if Tt < L:
                    if P is None: pk = np.unique(tk[a:b, Tt])
                    else:
                        v = P[a:b, Tt, i, :m].ravel(); v = v[v != 255]
                        u, c = np.unique(v, return_counts=True); pk = u[np.argsort(-c, kind="stable")]
                elif b < self.n_rows:
                    Tt -= L
                    pk = tk[b, Tt] if P is None else P[b, Tt, i, :m]
                    pk = pk[pk != 255]
                else: continue
                if len(pk): out.append((d, [Tt * E + int(e) for e in pk]))
            return out
        n = b + rt.dec_i
        for d, i in self.leads:
            Tt, nt = li + d, n
            if Tt >= L: Tt -= L; nt = n + 1
            if nt >= self.n_rows: continue
            ids = tk[nt, Tt] if P is None else P[nt, Tt, i, :m]
            ids = ids[ids != 255]
            if len(ids): out.append((d, [Tt * E + int(e) for e in ids]))
        return out
