"""The real runtime: routed experts live in pinned host RAM and are copied into GPU slots as the engine decides.

  host RAM   per MoE layer: gate_up [E, 2I, h], down [E, h, I], pinned (runtime/models.py)
  GPU        slots GU [S, 2I, h] and D [S, h, I]; the engine (runtime/engine.py) maps expert -> slot
  copy       one thread, one CUDA stream of its own; it asks the engine for the next chunk, copies it with a
             blocking pinned->GPU copy (the GIL is released during the copy, so the model keeps running), and
             reports it done. One chunk is in flight at a time, as in the replay.
  compute    OffloadedExperts replaces the MoE block's experts module. Per layer: the router's choice is read
             (the only host sync the layer needs anyway), the engine is told what the layer needs, predictions
             made from this layer are issued, and the experts run as they become available: resident ones
             first, the others when their copy lands. Contributions are summed in ascending expert order
             whatever order they were computed in, so the output is bit-identical to transformers' eager
             expert loop for every cache size, policy and predictor.

A slot is overwritten only while no kernel can still be reading it: the engine never evicts an expert the
current layer has not finished with, and every layer starts with a host sync (reading the router's choice), so
kernels of earlier layers have completed by the time their experts can be chosen as victims.
"""
import os, threading, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine import Engine


def rank_experts(idx, w):
    """The chosen experts ordered by the router's weight, best first. Used by the collector and by inline
    predictors, so both see the same order."""
    return idx.gather(-1, torch.argsort(w.float(), dim=-1, descending=True, stable=True))


def cross_logits(x2, W):
    """Cross-layer gate: router input x2 [n, h] through later routers W [d, E, h] -> [n, d, E] (float32)."""
    return torch.einsum("nh,deh->nde", x2.float(), W)


class OffloadedExperts(nn.Module):
    def __init__(self, rt, li):
        super().__init__()
        self.rt, self.li = [rt], li                    # list: keep the runtime out of the module tree

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return self.rt[0].run_layer(self.li, hidden_states, top_k_index, top_k_weights)


class Runtime:
    def __init__(self, model, tok, info, device="cuda:0", n_slots=None, budget_gb=None, reserve_gb=1.5):
        self.model, self.tok, self.info, self.dev = model, tok, info, torch.device(device)
        self.host = info["host"]; self.L = len(self.host); self.E, self.k, self.I, self.h = info["E"], info["k"], info["I"], info["h"]
        self.act = info["act"]; self.expert_bytes = info["expert_bytes"]
        for li, (_, _, b) in enumerate(info["blocks"]):
            b.experts = OffloadedExperts(self, li)
        torch.cuda.synchronize(self.dev)
        self.non_expert_gb = torch.cuda.memory_allocated(self.dev) / 1e9
        if n_slots is None:
            free, total = torch.cuda.mem_get_info(self.dev)      # other processes (the desktop) are outside `free`
            avail = min(budget_gb * 1e9 - self.non_expert_gb * 1e9, free) if budget_gb else free
            n_slots = int((avail - reserve_gb * 1e9) // self.expert_bytes)
        self.max_slots = min(n_slots, self.L * self.E)
        self.GU = torch.empty(self.max_slots, 2 * self.I, self.h, dtype=torch.bfloat16, device=self.dev)
        self.D = torch.empty(self.max_slots, self.h, self.I, dtype=torch.bfloat16, device=self.dev)
        self.cv = threading.Condition()
        self.eng = None; self.pred = None
        self.step = 0                                   # forward passes so far (one per prefill, one per decode token)
        self.stall = 0.0; self.prof = None; self.reorder = True
        self.copy_s = 0.0; self.copy_bytes = 0
        self._run = True
        self.copy_wait = "sync"; self.copy_poll_s = 2e-5  # how the copy thread waits for a chunk (see eval/overlap_test.py)
        self.ram = None; self.ssd = None                 # two-tier mode (enable_ssd)
        self.thread = threading.Thread(target=self._copy_loop, daemon=True); self.thread.start()

    # ---- configuration
    def configure(self, caps="max", policy="lru", nchunks=1, clear_stale=True, fixed=(), predictor=None, reorder=True, preload=(), caps_ram=None,
                  fetch_n=None, protect_n=None):
        """Fresh engine (cold cache). caps: int = one global pool, list = per-layer pools, "max" = every slot, one pool.
        caps_ram (two-tier mode, after enable_ssd): size of the RAM cache in experts; None = experts come from host RAM."""
        with self.cv:
            if self.eng is not None:                     # drop queued requests and let the chunks in flight land
                self.eng.hi.clear(); self.eng.lo.clear()
                if self.ram is not None: self.ram.hi.clear(); self.ram.lo.clear()
                while self.eng.inflight is not None or (self.ram is not None and self.ram.flying): self._wait()
            self.ram = None
            if caps_ram is not None:
                assert self.ssd is not None and caps_ram <= self.ssd["slots"], "call enable_ssd() with enough RAM slots first"
                self.ram = Engine(self.L, self.E, self.k, int(caps_ram), streams=self.ssd["streams"])
            if caps == "max": caps = self.max_slots - len(fixed)
            eng = Engine(self.L, self.E, self.k, caps, policy=policy, nchunks=nchunks, clear_stale=clear_stale, fixed=fixed, fetch_n=fetch_n, protect_n=protect_n)
            assert eng.n_slots <= self.max_slots, f"{eng.n_slots} slots requested, {self.max_slots} allocated"
            self.eng = eng; self.pred = predictor; self.reorder = reorder
            self.stall = 0.0; self.copy_s = 0.0; self.copy_bytes = 0
        for key in list(fixed) + list(preload):         # resident from the start: copy now, outside the timed region
            key = int(key)
            if key in eng.fixed: s = eng.fixed[key]
            else:
                p = eng.pool(key)
                if key in eng.slot or len(p) >= p.cap: continue
                s = eng.free.pop(); p.insert(key, -1); eng.slot[key] = s
            gu, dn = self.host[key // self.E]; e = key % self.E
            self.GU[s].copy_(gu[e]); self.D[s].copy_(dn[e])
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
                            job = self.eng.next_chunk(self._ready if self.ram is not None else None)
                            if job is not None: break
                        self.cv.wait()
                    if not self._run: return
                    r, ci = job; nch = self.eng.nchunks; ram = self.ram
                    if ram is not None:
                        ram.pinned.add(r.key); rs = ram.slot[r.key]
                if ram is not None: gu, dn, e = self.GUr, self.Dr, rs
                else: gu, dn = self.host[r.key // self.E]; e = r.key % self.E
                s = r.slot
                t0 = time.perf_counter()
                if nch == 1:
                    self.GU[s].copy_(gu[e], non_blocking=True); self.D[s].copy_(dn[e], non_blocking=True)
                elif nch == 3:                          # one chunk per linear layer, as ProMoE
                    if ci == 0: self.GU[s, :I].copy_(gu[e, :I], non_blocking=True)
                    elif ci == 1: self.GU[s, I:].copy_(gu[e, I:], non_blocking=True)
                    else: self.D[s].copy_(dn[e], non_blocking=True)
                else:                                   # nch equal pieces of the flattened expert
                    a = self.GU[s].view(-1); b = gu[e].view(-1); c = self.D[s].view(-1); d = dn[e].view(-1)
                    n = a.numel() + c.numel(); lo, hi = ci * n // nch, (ci + 1) * n // nch
                    if lo < a.numel(): a[lo:min(hi, a.numel())].copy_(b[lo:min(hi, a.numel())], non_blocking=True)
                    if hi > a.numel(): c[max(lo - a.numel(), 0):hi - a.numel()].copy_(d[max(lo - a.numel(), 0):hi - a.numel()], non_blocking=True)
                if self.copy_wait == "sync": stream.synchronize()
                else:                                   # poll an event instead of blocking inside the driver
                    ev = torch.cuda.Event(); ev.record(stream)
                    while not ev.query(): time.sleep(self.copy_poll_s)
                dt = time.perf_counter() - t0
                with self.cv:
                    self.copy_s += dt; self.copy_bytes += self.expert_bytes // nch
                    key = self.eng.chunk_done()
                    if ram is not None:
                        ram.pinned.discard(r.key)
                        if key is not None: ram.done(key)
                    self.cv.notify_all()

    # ---- two tiers: experts on the SSD, a RAM cache of limited size above it (plan.md WP-I)
    def enable_ssd(self, path, ram_slots, streams=4):
        """Write every routed expert to `path` (once) and switch on the RAM tier: `ram_slots` pinned expert buffers,
        filled by `streams` reader threads with O_DIRECT reads (the page cache is bypassed). configure(caps_ram=...)
        then makes the GPU link copy from the RAM cache instead of the full host store."""
        L, E = self.L, self.E
        row_gu = self.host[0][0][0].numel() * 2; row_d = self.host[0][1][0].numel() * 2; row = row_gu + row_d
        assert row_gu % 4096 == 0 and row_d % 4096 == 0
        if not os.path.exists(path) or os.path.getsize(path) != L * E * row:
            with open(path, "wb") as f:
                for gu, dn in self.host:
                    g = gu.view(torch.int16).numpy(); d = dn.view(torch.int16).numpy()
                    for e in range(E): g[e].tofile(f); d[e].tofile(f)
                f.flush(); os.fsync(f.fileno())
        self.GUr = torch.empty(ram_slots, 2 * self.I, self.h, dtype=torch.bfloat16, pin_memory=True)
        self.Dr = torch.empty(ram_slots, self.h, self.I, dtype=torch.bfloat16, pin_memory=True)
        direct = self.GUr.data_ptr() % 4096 == 0 and self.Dr.data_ptr() % 4096 == 0
        fd = os.open(path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
        self.ssd = dict(fd=fd, row=row, slots=ram_slots, streams=streams, direct=direct, read_s=0.0, reads=0,
                        gu=self.GUr.view(torch.int16).numpy(), d=self.Dr.view(torch.int16).numpy())
        self.readers = [threading.Thread(target=self._read_loop, daemon=True) for _ in range(streams)]
        for t in self.readers: t.start()

    def _ready(self, r):
        if r.key in self.ram.slot: return True
        self.ram.request(r.key, r.want, r.hi); self.cv.notify_all()
        return False

    def _read_loop(self):
        try:
            ssd = self.ssd
            while True:
                with self.cv:
                    job = None
                    while self._run:
                        if self.ram is not None:
                            job = self.ram.next_chunk()
                            if job is not None: break
                        self.cv.wait()
                    if not self._run: return
                    r = job[0]; ram = self.ram
                t0 = time.perf_counter()
                got = os.preadv(ssd["fd"], [memoryview(ssd["gu"][r.slot]).cast("B"), memoryview(ssd["d"][r.slot]).cast("B")], r.key * ssd["row"])
                assert got == ssd["row"]
                dt = time.perf_counter() - t0
                with self.cv:
                    ssd["read_s"] += dt; ssd["reads"] += 1
                    if ram is self.ram or ram.flying: ram.chunk_done(r)
                    self.cv.notify_all()
        except BaseException:
            import traceback
            traceback.print_exc(); os._exit(3)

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
        prof = self.prof
        if prof is not None: t_a = time.perf_counter(); stall_a = self.stall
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
        ram = self.ram
        with self.cv:
            eng.set_pos(pos); missing = eng.need(pos, keys)
            if ram is not None: ram.set_pos(pos); ram.need(pos, missing)
            if missing: self.cv.notify_all()
        if self.pred is not None:
            preds = self.pred.at_layer(self, li, hs, idx, w, idx_l)
            if preds:
                with self.cv:
                    for p_ in preds:                     # (d, keys) = wanted on the GPU; (d, keys, "ram") = only bring into RAM
                        d, pk = p_[0], p_[1]
                        if len(p_) == 2: eng.prefetch(pk, pos + d)
                        if ram is not None: ram.prefetch([kk for kk in pk if kk not in eng.slot], pos + d)
                    self.cv.notify_all()
        outs = {}; todo = list(keys)
        if missing and not self.reorder and len(keys) <= eng.pool(keys[0]).cap:     # wait for everything (if it can all be resident at once)
            t0 = time.perf_counter()
            with self.cv:
                while any(kk not in eng.slot for kk in todo): self._wait()
            self.stall += time.perf_counter() - t0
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
                    # bfloat16 before the product, where transformers multiplies in float32 (DeepSeek-V2 and Mixtral routers emit float32 weights)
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
                    for kk, _ in ready:
                        eng.done(kk)
                        if ram is not None: ram.done(kk)
                    self.cv.notify_all()
        final = torch.zeros_like(hs)
        if N == 1:
            for e in exps: final += outs[e]
        else:
            for e in exps: final.index_add_(0, sel[e], outs[e])
        if prof is not None:
            torch.cuda.current_stream(self.dev).synchronize(); t_b = time.perf_counter()
            prof.append((self.step, li, t_a, t_b, self.stall - stall_a, N, len(exps)))
        return final

    # ---- generation
    @torch.no_grad()
    def generate(self, ids, max_new, eos=(), seq_index=None, expect=None):
        """Greedy decode at batch 1. Returns dict(tokens, ttft, decode_s, stall_prefill, stall_decode, per-token times).
        ttft = wall time from the call to the first generated token (prefill + its argmax)."""
        model = self.model; dev = self.dev
        ids = ids.to(dev)
        with self.cv: self.eng.new_sequence()
        if self.pred is not None: self.pred.start_sequence(self, seq_index, ids)
        self.cur_token = None; self.prompt_ids = ids[0].tolist(); self.n_prompt = ids.shape[1]; self.dec_i = -1
        torch.cuda.synchronize(dev); s0 = self.stall
        t0 = time.perf_counter()
        out = model(input_ids=ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1); first = nxt.item()
        t1 = time.perf_counter(); s1 = self.stall
        toks = [first]; times = []; mism = 0
        last_logits = out.logits[0, -1]
        tp = t1
        for t in range(max_new - 1):
            if toks[-1] in eos: break
            self.cur_token = toks[-1]; self.dec_i = t
            out = model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1].argmax(-1); toks.append(nxt.item())
            tn = time.perf_counter(); times.append(tn - tp); tp = tn
        last_logits = out.logits[0, -1]
        t2 = time.perf_counter()
        if expect is not None:
            mism = sum(int(a != b) for a, b in zip(toks, expect))
        return dict(tokens=toks, n_prompt=int(ids.shape[1]), ttft=t1 - t0, decode_s=t2 - t1, n_decode=len(toks) - 1, stall_prefill=s1 - s0,
                    stall_decode=self.stall - s1, token_s=times, mismatches=mism, last_logits=last_logits.float().cpu())
