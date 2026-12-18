"""The runtime: the experts live in pinned host memory (CPU DRAM) and are copied into GPU slots as the engine decides.

  host       per MoE layer: gate_up [E, 2I, h], down [E, h, I], pinned (runtime/models.py)
  GPU        slots GU [S, 2I, h] and D [S, h, I]; the engine (runtime/engine.py) maps expert -> slot
  copy       one thread, one CUDA stream of its own; it asks the engine for the next chunk, copies it with a
             blocking pinned->GPU copy (the GIL is released during the copy, so the model keeps running), and
             reports it done. One chunk is in flight at a time.
  compute    OffloadedExperts replaces the MoE block's experts module. Per layer: the router's choice is read
             (the only host sync the layer needs anyway), the engine is told what the layer needs, predictions
             made from this layer are issued, and the experts run as they become available: the ones in the
             cache first, the others when their copy lands. Contributions are summed in ascending expert order
             whatever order they were computed in, so the output is bit-identical to transformers' eager
             expert loop for every cache size and predictor.

A slot is overwritten only while no kernel can still be reading it: the engine never evicts an expert the
current layer has not finished with, and every layer starts with a host sync (reading the router's choice), so
kernels of earlier layers have completed by the time their experts can be chosen as victims.
"""
import threading, time
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine import Engine


def rank_experts(idx, w):
    """The chosen experts ordered by the router's weight, best first."""
    return idx.gather(-1, torch.argsort(w.float(), dim=-1, descending=True, stable=True))


def cross_logits(x2, W):
    """The cross-layer heuristic: router input x2 [n, h] through the routers of later layers W [d, E, h] -> logits [n, d, E] (float32)."""
    return torch.einsum("nh,deh->nde", x2.float(), W)


class OffloadedExperts(nn.Module):
    def __init__(self, rt, li):
        super().__init__()
        self.rt, self.li = [rt], li                    # list: keep the runtime out of the module tree

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return self.rt[0].run_layer(self.li, hidden_states, top_k_index, top_k_weights)


class Runtime:
    def __init__(self, model, tok, info, device="cuda:0", reserve_gb=1.5):
        self.model, self.tok, self.info, self.dev = model, tok, info, torch.device(device)
        self.host = info["host"]; self.L = len(self.host); self.E, self.k, self.I, self.h = info["E"], info["k"], info["I"], info["h"]
        self.act = info["act"]; self.expert_bytes = info["expert_bytes"]
        for li, (_, _, b) in enumerate(info["blocks"]):
            b.experts = OffloadedExperts(self, li)
        torch.cuda.synchronize(self.dev)
        free, _ = torch.cuda.mem_get_info(self.dev)
        n_slots = int((free - reserve_gb * 1e9) // self.expert_bytes)
        self.max_slots = min(n_slots, self.L * self.E)
        self.GU = torch.empty(self.max_slots, 2 * self.I, self.h, dtype=torch.bfloat16, device=self.dev)
        self.D = torch.empty(self.max_slots, self.h, self.I, dtype=torch.bfloat16, device=self.dev)
        self.cv = threading.Condition()
        self.eng = None; self.pred = None
        self.step = 0                                   # forward passes so far (one per prefill, one per decode token)
        self.stall = 0.0                                # seconds the model has waited for experts
        self._run = True
        self.thread = threading.Thread(target=self._copy_loop, daemon=True); self.thread.start()

    # ---- configuration
    def configure(self, caps="max", nchunks=1, predictor=None, fetch_n=None, protect_n=None):
        """Fresh engine (empty cache). caps: number of slots in the cache, "max" = every slot."""
        assert nchunks in (1, 3)
        with self.cv:
            if self.eng is not None:                     # drop queued requests and let the chunk in flight land
                self.eng.hi.clear(); self.eng.lo.clear()
                while self.eng.inflight is not None: self._wait()
            if caps == "max": caps = self.max_slots
            eng = Engine(caps, nchunks=nchunks, fetch_n=fetch_n, protect_n=protect_n)
            assert eng.n_slots <= self.max_slots, f"{eng.n_slots} slots requested, {self.max_slots} allocated"
            self.eng = eng; self.pred = predictor
            self.stall = 0.0
        torch.cuda.synchronize(self.dev)

    def close(self):
        with self.cv:
            self._run = False; self.cv.notify_all()
        self.thread.join()

    # ---- copy thread
    def _copy_loop(self):
        try:
            self._copy_loop_inner()
        except BaseException:                           # never leave the model thread waiting on a dead copy thread
            import traceback, os
            traceback.print_exc(); os._exit(3)

    def _copy_loop_inner(self):
        stream = torch.cuda.Stream(self.dev); I = self.I
        with torch.cuda.stream(stream):
            while True:
                with self.cv:
                    job = None
                    while self._run:
                        if self.eng is not None and self.eng.inflight is None:
                            job = self.eng.next_chunk()
                            if job is not None: break
                        self.cv.wait()
                    if not self._run: return
                    r, ci = job; nch = self.eng.nchunks
                gu, dn = self.host[r.key // self.E]; e = r.key % self.E
                s = r.slot
                if nch == 1:
                    self.GU[s].copy_(gu[e], non_blocking=True); self.D[s].copy_(dn[e], non_blocking=True)
                else:                                   # nch == 3: one chunk per linear layer, as ProMoE
                    if ci == 0: self.GU[s, :I].copy_(gu[e, :I], non_blocking=True)
                    elif ci == 1: self.GU[s, I:].copy_(gu[e, I:], non_blocking=True)
                    else: self.D[s].copy_(dn[e], non_blocking=True)
                stream.synchronize()
                with self.cv:
                    self.eng.chunk_done()
                    self.cv.notify_all()

    def _wait(self):
        if not self.cv.wait(timeout=60.0):
            e = self.eng
            raise RuntimeError(f"no transfer finished in 60 s: pos={e.pos} hi={[(r.key, r.slot, r.done) for r in e.hi]} inflight={e.inflight and e.inflight.key} "
                               f"busy={len(e.busy)} free={len(e.free)} copy thread alive={self.thread.is_alive()}")

    # ---- one MoE layer
    def run_layer(self, li, hs, idx, w):
        L, E = self.L, self.E
        N = hs.shape[0]
        if li == 0: self.step += 1                      # a new forward pass (one prefill, or one decode token)
        idx_l = idx.tolist()                            # host sync: the router's choice
        pos = self.step * L + li
        if N == 1:
            row = idx_l[0]; order = sorted(range(len(row)), key=row.__getitem__)
            exps = [row[j] for j in order]
            sel = None
        else:                                           # prefill: tokens grouped by expert, as the eager loop does
            mask = F.one_hot(idx, num_classes=E).permute(2, 1, 0)
            exps = sorted({e for r in idx_l for e in r})
            sel = {}
        keys = [li * E + e for e in exps]
        eng = self.eng
        with self.cv:
            missing = eng.need(pos, keys)
            if missing: self.cv.notify_all()
        if self.pred is not None:
            preds = self.pred.at_layer(self, li, hs, idx, w, idx_l)
            if preds:
                with self.cv:
                    for d, pk in preds: eng.prefetch(pk, pos + d)     # keys predicted for the layer d layers ahead
                    self.cv.notify_all()
        outs = {}; todo = list(keys)
        while todo:
            with self.cv:
                ready = [(kk, eng.slot[kk]) for kk in todo if kk in eng.slot]
                if not ready:
                    t0 = time.perf_counter()
                    while not ready:
                        self._wait()
                        ready = [(kk, eng.slot[kk]) for kk in todo if kk in eng.slot]
                    self.stall += time.perf_counter() - t0
            for kk, s in ready:
                e = kk % E
                if N == 1:
                    j = order[exps.index(e)]
                    g, u = F.linear(hs, self.GU[s]).chunk(2, dim=-1)
                    c = F.linear(self.act(g) * u, self.D[s]) * w[0, j].reshape(1, 1)   # [1, 1], not 0-dim: a 0-dim float32 weight would be rounded to
                    # bfloat16 before the product, where transformers multiplies in float32 (DeepSeek-V2 routers emit float32 weights)
                    outs[e] = c.to(hs.dtype)
                else:
                    top_k_pos, token_idx = torch.where(mask[e])
                    g, u = F.linear(hs[token_idx], self.GU[s]).chunk(2, dim=-1)
                    c = F.linear(self.act(g) * u, self.D[s]) * w[token_idx, top_k_pos, None]
                    outs[e] = c.to(hs.dtype); sel[e] = token_idx
                todo.remove(kk)
            if len(todo) or len(eng.hi):                # someone may be waiting for these slots
                if N > 1 or len(todo): torch.cuda.current_stream(self.dev).synchronize()     # the kernels must be done before the slot is reused
                with self.cv:
                    for kk, _ in ready: eng.done(kk)
                    self.cv.notify_all()
        final = torch.zeros_like(hs)
        if N == 1:
            for e in exps: final += outs[e]
        else:
            for e in exps: final.index_add_(0, sel[e], outs[e])
        return final

    # ---- generation
    @torch.no_grad()
    def generate(self, ids, max_new, eos, seq_index, expect):
        """Greedy decode at batch 1. ttft = wall time from the call to the first generated token (prefill + its argmax),
        decode_s = wall time of the n_decode tokens after it, stall_prefill = time the prefill waited for experts,
        mismatches = generated tokens that differ from `expect`."""
        model = self.model; dev = self.dev
        ids = ids.to(dev)
        if self.pred is not None: self.pred.start_sequence(self, seq_index, ids)
        self.dec_i = -1                                 # -1 during prefill, then the index of the decode step
        torch.cuda.synchronize(dev); s0 = self.stall
        t0 = time.perf_counter()
        out = model(input_ids=ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1); first = nxt.item()
        t1 = time.perf_counter(); s1 = self.stall
        toks = [first]
        for t in range(max_new - 1):
            if toks[-1] in eos: break
            self.dec_i = t
            out = model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1); toks.append(nxt.item())
        last_logits = out.logits[0, -1]
        t2 = time.perf_counter()
        return dict(tokens=toks, n_prompt=int(ids.shape[1]), ttft=t1 - t0, decode_s=t2 - t1, n_decode=len(toks) - 1, stall_prefill=s1 - s0,
                    mismatches=sum(int(a != b) for a, b in zip(toks, expect)), last_logits=last_logits.float().cpu())
