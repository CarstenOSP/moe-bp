"""The expert cache and the transfer queue of the runtime (runtime/offload.py).

The engine decides which experts are in GPU memory, which slot a transfer lands in, what is evicted, and the order of
the transfers. It has no notion of time: the runtime calls `next_chunk` / `chunk_done` from a copy thread (under the
runtime's lock) and performs the copies on a separate CUDA stream.

Keys are layer * E + expert. A position is token * L + layer: the engine's notion of "when".

  cache        one pool of `caps` slots shared by all layers.
  eviction     least recently used, honouring protection: an expert predicted for a layer that has not run yet is not
               evicted by a prefetch, and an expert the current layer still has to run is never evicted. When a fetch
               for the current layer finds no unprotected expert, it evicts the least recently used protected one.
  chunks       an expert is moved in `nchunks` pieces; a fetch for the current layer waits for at most one chunk of a
               prefetch (ProMoE's chunked prefetch). Partly moved prefetches resume where they stopped.
  priority     fetches for the current layer (its missing experts) always go before prefetches.
  stale        when a layer's true experts are known, prefetch requests for that layer that turned out wrong are
               dropped (ProMoE's early preemption).
  done()       the caller reports each expert of the current layer as it finishes computing; its slot can then be
               reused while the layer waits for its other experts.
  fetch_n /    what a lead does with a prediction (both None = every predicted expert is fetched).
  protect_n    For a prediction made d layers ahead, the first fetch_n[d] experts of the ranked list are fetched
               (a lead that is not listed: all of them) and the following ones up to rank protect_n[d] are only
               protected: if such an expert is already in the cache, it is marked as recently used and is not
               evicted until its layer has run. Protection moves nothing to the GPU.
"""
from collections import OrderedDict, deque


class LRU:
    def __init__(self, cap):
        self.cap, self.d = cap, OrderedDict()          # key -> position it is wanted for (protection)

    def __len__(self): return len(self.d)

    def use(self, key, pos):
        if self.d[key] < pos: self.d[key] = pos
        self.d.move_to_end(key)

    def insert(self, key, want): self.d[key] = want
    def remove(self, key): del self.d[key]

    def victim(self, pos, force, busy):
        for kk, w in self.d.items():                   # least recently used first
            if w < pos: return kk
        if force:
            for kk in self.d:
                if kk not in busy: return kk
        return None


class Req:
    __slots__ = ("key", "want", "hi", "slot", "done", "queued")

    def __init__(self, key, want, hi):
        self.key, self.want, self.hi, self.slot, self.done, self.queued = key, want, hi, -1, 0, True


class Engine:
    def __init__(self, caps, nchunks=1, fetch_n=None, protect_n=None):
        self.nchunks = nchunks
        self.per_lead = fetch_n is not None or protect_n is not None
        self.fetch_n = {int(d): int(n) for d, n in (fetch_n or {}).items()}      # lead -> experts fetched
        self.protect_n = {int(d): int(n) for d, n in (protect_n or {}).items()}  # lead -> ranks protected
        self.n_slots = int(caps)
        self.pool = LRU(self.n_slots)
        self.free = list(range(self.n_slots - 1, -1, -1))
        self.slot = {}                                                          # key of an expert in the cache -> slot
        self.pending = {}                                                       # key -> Req (queued or in flight)
        self.hi, self.lo = deque(), deque()                                     # fetches for the current layer; prefetches
        self.inflight = None
        self._occ = 0                                                           # slots held by requests
        self.pos = 0; self.busy = set()
        self.predicted = {}                                                     # position -> keys predicted for it

    # ---- called by the model side
    def prefetch(self, keys, want):
        """Predictions for position `want`: request every expert that is neither in the cache nor requested.
        With per-lead counts only the first fetch_n[d] are requested and the next ones are protected."""
        if self.per_lead:
            d = want - self.pos
            nf = self.fetch_n.get(d, len(keys)); npr = max(nf, self.protect_n.get(d, 0))
            rest = keys[nf:npr]
            if nf: self._prefetch(keys[:nf], want)
            for key in rest:
                key = int(key)
                if key in self.slot: self.pool.use(key, want)
            return
        self._prefetch(keys, want)

    def _prefetch(self, keys, want):
        ps = self.predicted.setdefault(want, set())
        for key in keys:
            key = int(key)
            if key in ps: continue
            ps.add(key)
            if key in self.slot: self.pool.use(key, want)
            elif key in self.pending:
                r = self.pending[key]
                if r.want < want: r.want = want
            else:
                r = self.pending[key] = Req(key, want, False); self.lo.append(r)

    def need(self, pos, keys):
        """The true experts of the layer at `pos`. Returns the keys that are not in the cache; they are queued as
        fetches for the current layer (ahead of every prefetch). The ones in the cache are marked as in use."""
        self.pos = pos
        missing = []; front = []
        self.predicted.pop(pos, None)
        keys = [int(kk) for kk in keys]
        self.busy = set(keys)
        for key in keys:
            if key in self.slot:
                self.pool.use(key, pos)
            else:
                missing.append(key)
                r = self.pending.get(key)
                if r is None:
                    r = self.pending[key] = Req(key, pos, True); front.append(r)
                else:
                    r.want = pos
                    if not r.hi:
                        r.hi = True
                        if r.queued: self.lo.remove(r); front.append(r)   # in flight: it stays where it is and finishes first
        self.hi.extend(front)
        if self.lo:                                     # wrong predictions for layers that have now run
            keep = deque()
            for r in self.lo:
                if r.want <= pos: self._drop(r)
                else: keep.append(r)
            self.lo = keep
        return missing

    def done(self, key):
        """The current layer has finished computing with this expert; its slot may be reused."""
        self.busy.discard(key)

    # ---- called by the copy thread
    def _drop(self, r):
        del self.pending[r.key]
        if r.slot >= 0: self.free.append(r.slot); self._occ -= 1

    def _alloc(self, r):
        """Give the request a slot, evicting if the cache is full. False if nothing can be evicted now."""
        p = self.pool
        if len(p) + self._occ >= p.cap:
            v = p.victim(self.pos, r.hi, self.busy)
            if v is None:
                if r.hi:                               # take the slot of a queued, partly moved prefetch
                    for q in self.lo:
                        if q.slot >= 0:
                            self.lo.remove(q); self._drop(q); break
                    else:
                        return False
                else:
                    return False
            else:
                p.remove(v); self.free.append(self.slot.pop(v))
        r.slot = self.free.pop(); self._occ += 1
        return True

    def next_chunk(self):
        """The next piece to move: (request, chunk index), or None if there is nothing to do right now. The
        request is then in flight until chunk_done()."""
        if self.inflight is not None: return None
        for r in list(self.hi)[:1]:
            if r.slot < 0 and not self._alloc(r): return None      # blocked until the layer frees a slot
            self.hi.remove(r); r.queued = False; self.inflight = r
            return r, r.done
        if self.hi: return None
        for r in list(self.lo):
            if r.want < self.pos: self.lo.remove(r); self._drop(r); continue
            if r.slot < 0 and not self._alloc(r):
                self.lo.remove(r); del self.pending[r.key]; continue
            self.lo.remove(r); r.queued = False; self.inflight = r
            return r, r.done
        return None

    def chunk_done(self):
        """The chunk handed out by next_chunk() has arrived. Returns the key if its expert is now in the cache."""
        r = self.inflight; self.inflight = None
        r.done += 1
        if r.done < self.nchunks:
            r.queued = True
            (self.hi if r.hi else self.lo).appendleft(r)           # resume it next unless a fetch for the current layer is waiting
            return None
        del self.pending[r.key]; self._occ -= 1
        self.slot[r.key] = r.slot; self.pool.insert(r.key, r.want)
        return r.key
