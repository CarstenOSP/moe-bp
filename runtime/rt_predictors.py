"""Predictors for the real runtime. One interface (plan.md WP-F):

    start_sequence(rt, seq_index, ids)
    at_layer(rt, li, hs, idx, w, idx_l) -> [(d, keys)]     predictions made from MoE layer li: keys (layer * E +
                                                           expert) wanted d layers later (d may run into the next token)

  DumpPredictor   replays an offline prediction dump for the prompt being run (any predictor at zero inline cost:
                  ours, the gate, ProMoE's MLP, EAP, MoE-Infinity), or the true future routing ("perfect").
                  Decoding is greedy and the runtime is bit-exact, so the run follows the trace token for token;
                  the run checks this.
  GateInline      Fate / HOBBIT computed for real: the layer's router input goes through the routers of the next
                  p layers on the GPU, and the top experts are read back.
  TablesInline    our bounded tables + gate computed for real: the C predictor (predictors/fastpred.c) is fed
                  each layer's router outcome on the host. Used for the inline-equals-offline check and for the
                  predictor cost (E8).
"""
import ctypes, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "predictors"))
from offload import rank_experts, cross_logits  # noqa: E402

XH = 16      # cross-layer lookaheads computed per layer, as in the collector (same shapes -> same bits)


def n_fetch(m, E, k):
    return max(1, int(round(E / 4))) if m == "p75" else int(m)


class DumpPredictor:
    def __init__(self, P, dump_horizons, horizons, m, rows, L, E, k, tk=None, ram_horizons=()):
        """P [N, L, H, mm] (None with tk given = perfect). rows: seq_index -> (first row, prompt tokens).
        ram_horizons (two-tier runs): predictions at these lookaheads only bring the expert into RAM."""
        self.P, self.tk, self.rows, self.L, self.E, self.k = P, tk, rows, L, E, k
        ix = lambda d: list(dump_horizons).index(d) if P is not None else None
        self.hs = [(d, ix(d), False) for d in horizons] + [(d, ix(d), True) for d in ram_horizons]
        self.m = n_fetch(m, E, k)

    def start_sequence(self, rt, seq_index, ids):
        self.a, self.T0 = self.rows[seq_index]
        self.n_rows = self.rows.get(("n", seq_index), 1 << 60)

    def at_layer(self, rt, li, hs, idx, w, idx_l):
        L, E, P, tk, m = self.L, self.E, self.P, self.tk, self.m
        out = []
        b = self.a + self.T0
        if hs.shape[0] > 1 or rt.dec_i < 0:                 # the prefill pass
            a = self.a
            for d, hi, ram_only in self.hs:
                Tt = li + d
                if Tt < L:
                    if P is None: pk = np.unique(tk[a:b, Tt])
                    else:
                        v = P[a:b, Tt, hi, :m].ravel(); v = v[v != 255]
                        u, c = np.unique(v, return_counts=True); pk = u[np.argsort(-c, kind="stable")]
                elif b < self.n_rows:
                    Tt -= L
                    pk = tk[b, Tt] if P is None else P[b, Tt, hi, :m]
                    pk = pk[pk != 255]
                else: continue
                if len(pk): out.append((d, [Tt * E + int(e) for e in pk]) + (("ram",) if ram_only else ()))
            return out
        n = b + rt.dec_i
        for d, hi, ram_only in self.hs:
            Tt, nt = li + d, n
            if Tt >= L: Tt -= L; nt = n + 1
            if nt >= self.n_rows: continue
            ids = tk[nt, Tt] if P is None else P[nt, Tt, hi, :m]
            ids = ids[ids != 255]
            if len(ids): out.append((d, [Tt * E + int(e) for e in ids]) + (("ram",) if ram_only else ()))
        return out


class GateInline:
    def __init__(self, rt, p=1, m=None):
        self.W = torch.stack([b.gate.weight.detach().float() for _, _, b in rt.info["blocks"]])
        self.p, self.m, self.L, self.E = p, n_fetch(m or rt.k, rt.E, rt.k), rt.L, rt.E
        self.calls = 0; self.seconds = 0.0

    def start_sequence(self, rt, seq_index, ids): pass

    def at_layer(self, rt, li, hs, idx, w, idx_l):
        hi = min(self.p, self.L - 1 - li)
        if hi <= 0: return []
        t0 = time.perf_counter()
        lg = cross_logits(hs, self.W[li + 1:li + 1 + hi])                   # [n, hi, E]
        top = lg.topk(self.m, -1).indices
        if hs.shape[0] == 1:
            rows = top[0].tolist()
            out = [(d + 1, [(li + d + 1) * self.E + e for e in rows[d]]) for d in range(hi)]
        else:                                                               # prefill: union over tokens, most-voted first
            cnt = torch.zeros(hi, self.E, device=hs.device).scatter_add_(1, top.permute(1, 0, 2).reshape(hi, -1), torch.ones(hi, top.shape[0] * self.m, device=hs.device))
            order = cnt.argsort(-1, descending=True).tolist(); nz = (cnt > 0).sum(-1).tolist()
            out = [(d + 1, [(li + d + 1) * self.E + e for e in order[d][:nz[d]]]) for d in range(hi)]
        self.calls += 1; self.seconds += time.perf_counter() - t0
        return out


class TablesInline:
    def __init__(self, rt, horizons, m=None, log2rows=13, log2rows_early=11, lr=0.05, blr=0.02, full_horizon=8, record=False):
        import fast
        self.C = fast.lib(); self.Inputs = fast.Inputs
        self.L, self.E, self.k = rt.L, rt.E, rt.k
        self.horizons = list(horizons); self.m = n_fetch(m or rt.k, rt.E, rt.k); self.mm = min(16, rt.E); self.Hf = full_horizon
        self.preds = {d: self.C.pred_new(self.L, self.E, self.k, d, log2rows, log2rows_early, lr, blr, 7, fast.ALL) for d in self.horizons}
        self.W = torch.stack([b.gate.weight.detach().float() for _, _, b in rt.info["blocks"]])
        self.out = (ctypes.c_uint8 * self.mm)()
        self.record = [] if record else None                 # (seq, decode step, target layer, d, ranked ids)
        self.calls = 0; self.t_gate = 0.0; self.t_tables = 0.0

    def start_sequence(self, rt, seq_index, ids):
        self.seq = seq_index
        self.toks = None; self.sets = [None] * self.L        # previous token's experts per layer (decode)
        self.pf_rank = [None] * self.L; self.pf_xl = [None] * self.L; self.pf_sets = [None] * self.L
        self.xl = [None] * self.L                            # this token's cross-layer logits per source layer (decode)
        self.rank = [None] * self.L

    def _inputs(self, tok, prev_tok, pprev_tok, src=None, prev_set=None, heur=None):
        I = self.Inputs(); I.tok, I.prev_tok, I.pprev_tok = tok, prev_tok, pprev_tok
        if src is not None:
            for j, e in enumerate(src): I.src[j] = e
        if prev_set is not None:
            I.has_prev = 1
            for j, e in enumerate(prev_set): I.prev_set[j] = e
        if heur is not None:
            I.has_heur = 1; ctypes.memmove(I.heur, heur.ctypes.data, 4 * self.E)
        return I

    def at_layer(self, rt, li, hs, idx, w, idx_l):
        L, E, k, C = self.L, self.E, self.k, self.C
        t0 = time.perf_counter()
        hi = min(XH, L - 1 - li)
        xl = cross_logits(hs, self.W[li + 1:li + 1 + hi])[:, :self.Hf].to(torch.float16).cpu().numpy() if hi > 0 else None    # [n, <=Hf, E]
        ranked = rank_experts(idx, w).to(torch.uint8).cpu().numpy()
        truth = np.sort(np.asarray(idx_l, dtype=np.uint8), axis=-1)
        t1 = time.perf_counter(); self.t_gate += t1 - t0
        out = []
        if hs.shape[0] > 1 or rt.dec_i < 0:                 # prefill pass: train only (predict + update per token, in order)
            ids = np.asarray(rt.prompt_ids, dtype=np.int32)
            self.pf_rank[li] = np.ascontiguousarray(ranked); self.pf_xl[li] = xl; self.pf_sets[li] = np.ascontiguousarray(truth)
            for d, p in self.preds.items():
                src = self.pf_rank[li - d] if li >= d else None
                heur = np.ascontiguousarray(self.pf_xl[li - d][:, d - 1]).view(np.uint16) if (li >= d and d <= self.Hf) else None
                C.pred_prefill_layer(p, li, len(ids), ids.ctypes.data, self.pf_sets[li].ctypes.data, src.ctypes.data if src is not None else None,
                                     heur.ctypes.data if heur is not None else None)
            self.sets[li] = truth[-1]; self.last = (int(ids[-1]), int(ids[-2]) if len(ids) > 1 else -1)
            cur, prev = self.last
            for d, p in self.preds.items():                  # early layers of the first decode token
                Tt = li + d - L
                if 0 <= Tt < d:
                    C.pred_predict(p, Tt, ctypes.byref(self._inputs(0, cur, prev, prev_set=self.sets[Tt])), self.out, self.mm)
                    r = list(self.out)
                    if self.record is not None: self.record.append((self.seq, 0, Tt, d, r))
                    out.append((d, [Tt * E + e for e in r[:self.m]]))
            self.calls += 1; self.t_tables += time.perf_counter() - t1
            return out
        cur = rt.cur_token; prev, pprev = self.last
        tr = (ctypes.c_uint8 * k)(*truth[0].tolist())
        for d, p in self.preds.items(): C.pred_update(p, li, tr)
        if li == 0: self.new_sets = [None] * L
        self.new_sets[li] = truth[0]
        self.xl[li] = xl[0].astype(np.float32) if xl is not None else None
        for d, p in self.preds.items():
            Tt = li + d
            if Tt < L:
                heur = np.ascontiguousarray(self.xl[li][d - 1]) if d <= self.Hf else None
                I = self._inputs(cur, prev, pprev, src=ranked[0].tolist(), prev_set=self.sets[Tt], heur=heur)
                step = rt.dec_i
            else:
                Tt -= L
                I = self._inputs(0, cur, prev, prev_set=self.new_sets[Tt]); step = rt.dec_i + 1
            C.pred_predict(p, Tt, ctypes.byref(I), self.out, self.mm)
            r = list(self.out)
            if self.record is not None: self.record.append((self.seq, step, Tt, d, r))
            out.append((d, [Tt * E + e for e in r[:self.m]]))
        if li == L - 1:
            self.sets = self.new_sets; self.last = (cur, prev)
        self.calls += 1; self.t_tables += time.perf_counter() - t1
        return out

    def close(self):
        for p in self.preds.values(): self.C.pred_free(p)
