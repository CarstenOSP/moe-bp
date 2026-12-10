"""Cache + transfer-queue engine shared by the replay (analysis/replay.py) and the real runtime (runtime/offload.py).

The engine owns every policy decision: which experts are on the GPU, which slot a transfer lands in, what
is evicted, and the order of transfers on the link. It has no notion of time. A backend drives it:
  * the replay advances a simulated clock and calls `next_chunk` / `chunk_done` at simulated times;
  * the real runtime calls the same two methods from a copy thread (under the runtime's lock) and performs
    the copies on a separate CUDA stream.
Because both use this file, a configuration means the same thing in the replay and in a real run.

Keys are layer * E + expert. A position is token * L + layer: the engine's notion of "when".

Mechanisms (all optional, see the constructor):
  pools        one global pool of `caps` slots, or one pool per layer (`caps` a list). Fate's layout (first
               layers fully cached, the rest split evenly) is just a list of per-layer capacities.
  policy       lru | arc | hobbit eviction, each honouring protection: an expert predicted for a layer that has
               not run yet is not evicted by a prefetch, and an expert the current layer still has to run is
               never evicted.
  fixed        a set of experts that are resident from the start and never evicted (Static baseline).
  chunks       an expert is moved in `nchunks` pieces; a demand fetch waits for at most one chunk of a
               prefetch (ProMoE's chunked prefetch). Partly moved prefetches resume where they stopped.
  demand first demand fetches (the current layer's missing experts) always go before prefetches.
  clear_stale  when a layer's true experts are known, prefetch requests for that layer that turned out wrong
               are dropped (ProMoE's early preemption).
  done()       the caller reports each expert of the current layer as it finishes computing; its slot can then
               be reused, so caches smaller than k experts work (the layer runs its experts as they arrive).
  fetch_n /    per-lead use of a prediction (both None = every predicted expert is fetched, the study's rule).
  protect_n    For a prediction made d layers ahead, the first fetch_n[d] experts of the ranked list are fetched
               (a lead that is not listed: all of them) and the following ones up to rank protect_n[d] are only
               protected: if such an expert is already resident it is marked as wanted and is not evicted until
               its layer has run. Protection moves nothing over the link.
"""
from collections import OrderedDict, deque
import numpy as np


class LRU:
    def __init__(self, cap, eng):
        self.cap, self.eng, self.d = cap, eng, OrderedDict()          # key -> position it is wanted for (protection)

    def __len__(self): return len(self.d)
    def __contains__(self, key): return key in self.d

    def use(self, key, pos, predicted=False):
        if self.d[key] < pos: self.d[key] = pos
        self.d.move_to_end(key)

    def insert(self, key, want): self.d[key] = want
    def remove(self, key): del self.d[key]

    def victim(self, pos, force, busy, incoming=None):
        pin = self.eng.pinned
        for kk, w in self.d.items():                   # least recently used first
            if w < pos and kk not in pin: return kk
        if force:
            for kk in self.d:
                if kk not in busy and kk not in pin: return kk
        return None


class ARC:
    """Adaptive Replacement Cache (Megiddo & Modha), the policy Fate uses. T1 = seen once recently, T2 = seen
    at least twice, B1 / B2 = ghosts of keys evicted from T1 / T2. Only real uses count as accesses; a
    prediction for a resident expert only protects it."""
    def __init__(self, cap, eng):
        self.cap, self.eng, self.p = cap, eng, 0.0
        self.t1, self.t2, self.b1, self.b2 = OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()

    def __len__(self): return len(self.t1) + len(self.t2)
    def __contains__(self, key): return key in self.t1 or key in self.t2

    def use(self, key, pos, predicted=False):
        t = self.t1 if key in self.t1 else self.t2
        w = max(t[key], pos)
        if predicted: t[key] = w; return
        del t[key]; self.t2[key] = w

    def insert(self, key, want):
        if key in self.b1:
            self.p = min(self.cap, self.p + max(1.0, len(self.b2) / max(len(self.b1), 1))); del self.b1[key]; self.t2[key] = want
        elif key in self.b2:
            self.p = max(0.0, self.p - max(1.0, len(self.b1) / max(len(self.b2), 1))); del self.b2[key]; self.t2[key] = want
        else:
            self.t1[key] = want
        for b in (self.b1, self.b2):
            while len(b) > self.cap: b.popitem(last=False)

    def remove(self, key):
        if key in self.t1: del self.t1[key]; self.b1[key] = None
        else: del self.t2[key]; self.b2[key] = None

    def victim(self, pos, force, busy, incoming=None):
        first = self.t1 if (self.t1 and (len(self.t1) > self.p or (incoming in self.b2 and len(self.t1) == int(self.p)))) else self.t2
        order = (first, self.t2 if first is self.t1 else self.t1); pin = self.eng.pinned
        for t in order:
            for kk, w in t.items():
                if w < pos and kk not in pin: return kk
        if force:
            for t in order:
                for kk in t:
                    if kk not in busy and kk not in pin: return kk
        return None


class Hobbit:
    """HOBBIT's multidimensional policy without the mixed-precision term: evict the lowest
        p = w_lru * R/T + w_lfu * F/T + w_fld * (1 - ((l_e - l_cur + L) mod L) / L)
    R = token index of the last use, F = number of uses in this sequence, T = tokens so far in the sequence.
    The paper leaves the weights to the user; LHU (high-precision use) equals LFU when nothing is quantized."""
    def __init__(self, cap, eng, w=(0.25, 0.5, 0.25)):
        self.cap, self.eng, self.w = cap, eng, w
        self.want = {}

    def __len__(self): return len(self.want)
    def __contains__(self, key): return key in self.want

    def use(self, key, pos, predicted=False):
        if self.want[key] < pos: self.want[key] = pos

    def insert(self, key, want): self.want[key] = want
    def remove(self, key): del self.want[key]

    def victim(self, pos, force, busy, incoming=None):
        e = self.eng
        keys = np.fromiter(self.want.keys(), dtype=np.int64, count=len(self.want))
        wants = np.fromiter(self.want.values(), dtype=np.int64, count=len(self.want))
        T = max(e.tok_in_seq, 1); L = e.L
        pr = self.w[0] * e.last_tok[keys] / T + self.w[1] * e.freq[keys] / T + self.w[2] * (1.0 - ((keys // e.E - pos % L + L) % L) / L)
        pin = e.pinned
        ok = wants < pos
        if pin: ok &= np.array([int(kk) not in pin for kk in keys])
        if not ok.any():
            if not force: return None
            ok = np.array([int(kk) not in busy and int(kk) not in pin for kk in keys])
            if not ok.any(): return None
        pr = np.where(ok, pr, np.inf)
        return int(keys[int(np.argmin(pr))])


POLICIES = {"lru": LRU, "arc": ARC, "hobbit": Hobbit}


class Req:
    __slots__ = ("key", "want", "hi", "slot", "done", "queued", "issued_pos")

    def __init__(self, key, want, hi, issued_pos):
        self.key, self.want, self.hi, self.slot, self.done, self.queued, self.issued_pos = key, want, hi, -1, 0, True, issued_pos


class Engine:
    def __init__(self, L, E, k, caps, policy="lru", nchunks=1, clear_stale=True, fixed=(), preload=(), streams=1, fetch_n=None, protect_n=None):
        self.L, self.E, self.k, self.nchunks, self.clear_stale = L, E, k, nchunks, clear_stale
        self.per_lead = fetch_n is not None or protect_n is not None
        self.fetch_n = {int(d): int(n) for d, n in (fetch_n or {}).items()}      # lead -> experts fetched (keys may be JSON strings)
        self.protect_n = {int(d): int(n) for d, n in (protect_n or {}).items()}  # lead -> ranks protected
        self.streams = streams                          # transfers in flight at once (1 for the GPU link; >1 for parallel SSD reads)
        self.flying = set(); self.pinned = set()        # requests in flight (streams > 1); keys that must not be evicted right now
        self.per_layer = not isinstance(caps, (int, np.integer))
        caps_l = list(caps) if self.per_layer else [int(caps)]
        self.pools = [POLICIES[policy](c, self) for c in caps_l]
        self.fixed = {int(kk): i for i, kk in enumerate(fixed)}                  # key -> slot, never evicted
        self.n_slots = len(self.fixed) + sum(caps_l)
        self.free = list(range(self.n_slots - 1, len(self.fixed) - 1, -1))
        self.slot = dict(self.fixed)                                            # resident key -> slot
        self.pending = {}                                                       # key -> Req (queued or in flight)
        self.hi, self.lo = deque(), deque()
        self.inflight = None
        self._occ = [0] * len(self.pools)                                       # slots held by requests, per pool
        self.pos = 0; self.busy = set(); self.fresh = set()
        self.last_tok = np.zeros(L * E, dtype=np.int64); self.freq = np.zeros(L * E, dtype=np.int64); self.tok_in_seq = 0
        self.predicted = {}                                                     # want position -> set of predicted keys
        self.c = dict(cached=0, prefetched=0, late=0, demand=0, transfers=0, chunks=0, wasted=0, dropped=0, skipped=0,
                      pred=0, pred_ready=0, pred_correct=0, pred_good=0, need=0)
        for kk in preload:                                                      # start with these resident (warm start)
            kk = int(kk)
            if kk in self.slot: continue
            p = self.pool(kk)
            if len(p) < p.cap: p.insert(kk, -1); self.slot[kk] = self.free.pop()

    def pool(self, key): return self.pools[key // self.E] if self.per_layer else self.pools[0]

    # ---- called by the model side
    def new_sequence(self):
        self.freq[:] = 0; self.last_tok[:] = 0; self.tok_in_seq = 0

    def set_pos(self, pos):
        self.pos = pos
        if pos % self.L == 0: self.tok_in_seq += 1

    def prefetch(self, keys, want):
        """Predictions for position `want`: request every expert that is neither resident nor requested.
        With per-lead counts only the first fetch_n[d] are requested and the next ones are protected."""
        if self.per_lead:
            d = want - self.pos
            nf = self.fetch_n.get(d, len(keys)); npr = max(nf, self.protect_n.get(d, 0))
            rest = keys[nf:npr]
            if nf: self._prefetch(keys[:nf], want)
            for key in rest:
                key = int(key)
                if key in self.slot and key not in self.fixed: self.pool(key).use(key, want, predicted=True)
            return
        self._prefetch(keys, want)

    def _prefetch(self, keys, want):
        ps = self.predicted.setdefault(want, set())
        for key in keys:
            key = int(key)
            if key in ps: continue
            ps.add(key); self.c["pred"] += 1
            if key in self.fixed: continue
            if key in self.slot: self.pool(key).use(key, want, predicted=True)
            elif key in self.pending:
                r = self.pending[key]
                if r.want < want: r.want = want
            else:
                r = self.pending[key] = Req(key, want, False, self.pos); self.lo.append(r)

    def need(self, pos, keys):
        """The true experts of the layer at `pos`. Returns the keys that are not resident; they are queued as
        demand fetches (ahead of every prefetch). Resident ones are marked as in use."""
        self.pos = pos
        c = self.c; missing = []; front = []
        ps = self.predicted.pop(pos, ())
        tok = self.tok_in_seq
        keys = [int(kk) for kk in keys]
        c["need"] += len(keys)
        self.busy = set(keys)
        for key in keys:
            self.freq[key] += 1; self.last_tok[key] = tok
            if key in ps: c["pred_correct"] += 1
            if key in self.slot:
                if key in ps: c["pred_good"] += 1
                if key in self.fresh: self.fresh.discard(key); c["prefetched"] += 1
                else: c["cached"] += 1
                if key not in self.fixed: self.pool(key).use(key, pos)
            else:
                missing.append(key)
                r = self.pending.get(key)
                if r is None:
                    c["demand"] += 1; r = self.pending[key] = Req(key, pos, True, pos); front.append(r)
                else:
                    c["late"] += 1; r.want = pos
                    if not r.hi:
                        r.hi = True
                        if r.queued: self.lo.remove(r); front.append(r)   # in flight: it stays where it is and finishes first
        for key in ps:
            if key in self.slot: c["pred_ready"] += 1
        self.hi.extend(front)
        if self.clear_stale and self.lo:                # wrong predictions for layers that have now run
            keep = deque()
            for r in self.lo:
                if r.want <= pos: self._drop(r)
                else: keep.append(r)
            self.lo = keep
        return missing

    def request(self, key, want, hi):
        """Two-tier use: the tier above wants this expert (hi = it is waiting for it now)."""
        if key in self.slot:
            if not hi: self.pool(key).use(key, want, predicted=True)
            return
        r = self.pending.get(key)
        if r is None:
            r = self.pending[key] = Req(key, want, hi, self.pos); (self.hi if hi else self.lo).append(r)
        else:
            if r.want < want: r.want = want
            if hi and not r.hi:
                r.hi = True
                if r.queued: self.lo.remove(r); self.hi.append(r)

    def done(self, key):
        """The current layer has finished computing with this expert; its slot may be reused."""
        self.busy.discard(key)

    def resident(self, key): return key in self.slot

    # ---- called by the link side
    def _drop(self, r):
        del self.pending[r.key]; self.c["dropped"] += 1
        if r.slot >= 0: self.free.append(r.slot); self._occ[self._pid(r.key)] -= 1

    def _pid(self, key): return key // self.E if self.per_layer else 0

    def _alloc(self, r):
        """Give the request a slot, evicting if its pool is full. False if nothing can be evicted now."""
        pid = self._pid(r.key); p = self.pools[pid]
        if len(p) + self._occ[pid] >= p.cap:
            v = p.victim(self.pos, r.hi, self.busy, r.key)
            if v is None:
                if r.hi:                               # take the slot of a queued, partly moved prefetch in this pool
                    for q in self.lo:
                        if q.slot >= 0 and self._pid(q.key) == pid:
                            self.lo.remove(q); self._drop(q); break
                    else:
                        return False
                else:
                    return False
            else:
                p.remove(v); self.free.append(self.slot.pop(v))
                if v in self.fresh: self.fresh.discard(v); self.c["wasted"] += 1
        r.slot = self.free.pop(); self._occ[pid] += 1
        return True

    def next_chunk(self, ready=None):
        """The next piece to move: (request, chunk index), or None if there is nothing to do right now. The
        request is then in flight until chunk_done(). `ready(request)` (two-tier use) says whether the source
        of a request is available; requests that are not ready are passed over and stay queued."""
        if self.streams == 1:
            if self.inflight is not None: return None
        elif len(self.flying) >= self.streams: return None
        for r in (list(self.hi) if ready is not None else list(self.hi)[:1]):
            if ready is not None and not ready(r): continue
            if r.slot < 0 and not self._alloc(r): return None      # demand fetch blocked until the layer frees a slot
            self.hi.remove(r); r.queued = False; self._fly(r)
            return r, r.done
        if self.hi and ready is None: return None
        for r in list(self.lo):
            if r.want < self.pos: self.lo.remove(r); self._drop(r); continue
            if ready is not None and not ready(r): continue
            if r.slot < 0 and not self._alloc(r):
                self.lo.remove(r); del self.pending[r.key]; self.c["skipped"] += 1; continue
            self.lo.remove(r); r.queued = False; self._fly(r)
            return r, r.done
        return None

    def _fly(self, r):
        if self.streams == 1: self.inflight = r
        else: self.flying.add(r)

    def chunk_done(self, r=None):
        """The chunk handed out by next_chunk() has arrived. Returns the key if its expert is now resident."""
        if self.streams == 1: r = self.inflight; self.inflight = None
        else: self.flying.discard(r)
        r.done += 1; self.c["chunks"] += 1
        if r.done < self.nchunks:
            r.queued = True
            (self.hi if r.hi else self.lo).appendleft(r)           # resume it next unless a demand fetch is waiting
            return None
        del self.pending[r.key]; self._occ[self._pid(r.key)] -= 1
        self.slot[r.key] = r.slot; self.pool(r.key).insert(r.key, r.want); self.c["transfers"] += 1
        if not r.hi: self.fresh.add(r.key)
        return r.key

    def stats(self):
        c = dict(self.c); n = max(c["need"], 1)
        c["hit_rate"] = (c["cached"] + c["prefetched"]) / n
        c["source"] = {s: c[s] / n for s in ("cached", "prefetched", "late", "demand")}
        c["fetch_rate"] = c["pred_ready"] / max(c["pred"], 1)
        c["pred_accuracy"] = c["pred_correct"] / n
        c["good_pred"] = c["pred_good"] / n
        c["wasted"] = c["wasted"] + len(self.fresh)
        return c
