"""Engine-driven replay (plan.md WP-E): the simulated-clock twin of the real runtime.

It drives runtime/engine.py, the same cache / queue code the real runtime uses, with a simulated clock, so a
configuration (pools, eviction policy, chunking, reordered execution, predictor, horizons) means the same
thing here and in a real run. What is simulated is only time:

  compute   per decode token and MoE layer T: pre[T] ms from the end of the previous layer's experts to the
            moment the router's choice is known (attention, norms, router, and for layer 0 everything
            between tokens), then ex1 ms per routed expert. Prefill of n tokens: pre_pf[T] = a_T + b_T * n,
            and c0 + c1 * (tokens routed to it) per expert. All measured by runtime/profile_compute.py.
  link      one chunk in flight; a chunk of an expert takes overhead + bytes / bandwidth. Demand fetches go
            first but cannot interrupt the chunk in flight.
  layer     resident experts run first; the layer stalls only when it has nothing left to run and waits for
            the link (reorder=True). With reorder=False it waits for all of its experts first.

Predictions come from dumps ([N, L, H, m] ranked ids per target layer and lookahead) or are perfect.
Outputs: decode ms per token, TTFT per sequence, stall time, hit rate, where needed experts came from,
prediction accuracy, fetch rate and GoodPred (ProMoE), bytes moved.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime"))
from engine import Engine  # noqa: E402

G = {}        # tk, seq, phase, L, E, k, pred{name: P}, horizons{name: [d]}, timing


def fetch_count(cfg, T):
    m = cfg.get("m", G["k"])
    if m == "p75": return max(1, int(round(G["E"] / 4)))            # Fate: experts above the 75th percentile
    if m == "link":                                                 # Fate: n = layer time / expert transfer time
        tx = cfg["overhead_ms"] + cfg["expert_mb"] / cfg["gb_per_s"]
        return max(1, min(16, int((cfg["pre"][T] + cfg["ex1"] * G["k"]) * cfg.get("compute_scale", 1.0) // tx)))
    return m


def simulate(cfg):
    tk, seq, phase = G["tk"], G["seq"], G["phase"]
    L, E, k = G["L"], G["E"], G["k"]
    pred = cfg.get("pred", "none"); perfect = pred == "perfect"
    P = G["pred"].get(pred)
    hs = [(d, G["horizons"][pred].index(d)) for d in cfg.get("horizons", [])] if pred not in ("none", "perfect") else [(d, None) for d in cfg.get("horizons", [])] if perfect else []
    cs = cfg.get("compute_scale", 1.0)
    pre = [x * cs for x in cfg["pre"]]; ex1 = cfg["ex1"] * cs
    pf = cfg.get("prefill")                                         # dict(a=[L], b=[L], c0, c1) or None: prefill only warms
    nch = cfg.get("nchunks", 1)
    tchunk = cfg["overhead_ms"] + cfg["expert_mb"] / nch / cfg["gb_per_s"]   # MB / (GB/s) = ms
    reorder = cfg.get("reorder", True)
    pred_ms = cfg.get("pred_ms", 0.0)
    eng = Engine(L, E, k, cfg["caps"], policy=cfg.get("policy", "lru"), nchunks=nch, clear_stale=cfg.get("clear_stale", True),
                 fixed=cfg.get("fixed", ()), preload=cfg.get("preload", ()), fetch_n=cfg.get("fetch_n"), protect_n=cfg.get("protect_n"))
    N = min(len(tk), cfg.get("limit") or len(tk))
    st = dict(clock=0.0, fin=None, stall=0.0)

    def kick(t):
        if st["fin"] is None and eng.next_chunk() is not None: st["fin"] = t + tchunk

    def advance(t):
        while st["fin"] is not None and st["fin"] <= t:
            f = st["fin"]; st["fin"] = None; eng.chunk_done(); kick(f)

    def run_layer(pos, keys, cost, preds):
        """One MoE layer: tell the engine what the layer needs (demand fetches are queued first), issue the
        predictions made from this layer, then run the experts as they become available."""
        eng.set_pos(pos)
        missing = eng.need(pos, keys); kick(st["clock"])
        if preds:
            st["clock"] += pred_ms
            for pk, want in preds: eng.prefetch(pk, want)
            kick(st["clock"])
        todo = list(keys)
        if missing and not reorder and len(keys) <= eng.pool(keys[0]).cap:   # wait for all of them (if they can all be resident at once)
            t0 = st["clock"]
            while any(not eng.resident(kk) for kk in todo):
                assert st["fin"] is not None, "stalled with the link idle"
                st["clock"] = max(st["clock"], st["fin"]); advance(st["clock"])
            st["stall"] += st["clock"] - t0
        while todo:
            ready = [kk for kk in todo if eng.resident(kk)]
            if not ready:
                assert st["fin"] is not None, "stalled with the link idle"
                t0 = st["clock"]; st["clock"] = max(st["clock"], st["fin"]); advance(st["clock"]); st["stall"] += st["clock"] - t0
                continue
            for kk in ready:
                st["clock"] += cost(kk); todo.remove(kk)
            for kk in ready: eng.done(kk)
            kick(st["clock"]); advance(st["clock"])

    def warm_layer(pos, keys):
        """Prefill without timing: the layer's experts end up in the cache, no time passes."""
        eng.set_pos(pos); eng.need(pos, keys)
        while eng.hi or eng.inflight is not None:
            if eng.inflight is None and eng.next_chunk() is None:
                for kk in keys: eng.done(kk)
                if eng.next_chunk() is None: break
            eng.chunk_done()
        for kk in keys: eng.done(kk)

    seqs = []
    n = 0
    while n < N:
        s = seq[n]; a = n
        while n < N and seq[n] == s and phase[n] == 0: n += 1
        b = n
        while n < N and seq[n] == s: n += 1
        eng.new_sequence()
        t_start = st["clock"]; stall0 = st["stall"]
        npf = b - a
        # ---- prefill: one pass over tokens a..b-1 (position = a * L + T)
        for T in range(L if npf else 0):
            pos = a * L + T
            ids, counts = np.unique(tk[a:b, T], return_counts=True)
            keys = [T * E + int(e) for e in ids]
            if pf is None:
                warm_layer(pos, keys); continue
            st["clock"] += (pf["a"][T] + pf["b"][T] * npf) * cs; advance(st["clock"])
            cnt = {T * E + int(e): int(c) for e, c in zip(ids, counts)}
            preds = []
            for d, hi in hs:
                Tt = T + d
                if Tt < L:                                           # a later layer of the same pass: union over tokens, most-voted first
                    if perfect: pk = np.unique(tk[a:b, Tt])
                    else:
                        v = P[a:b, Tt, hi, :fetch_count(cfg, T)].ravel(); v = v[v != 255]
                        u, c = np.unique(v, return_counts=True); pk = u[np.argsort(-c, kind="stable")]
                elif b < n:                                          # first layers of the first decode token
                    Tt -= L
                    if perfect: pk = tk[b, Tt]
                    else:
                        pk = P[b, Tt, hi, :fetch_count(cfg, T)]; pk = pk[pk != 255]
                else: continue
                if len(pk): preds.append(([Tt * E + int(e) for e in pk], pos + d))
            run_layer(pos, keys, lambda kk: (pf["c0"] + pf["c1"] * cnt[kk]) * cs, preds)
        ttft = st["clock"] - t_start; stall_pf = st["stall"] - stall0
        t_dec = st["clock"]; stall1 = st["stall"]; x0 = eng.c["transfers"]
        # ---- decode tokens b..n-1
        for i in range(b, n):
            nxt = i + 1 < n
            for T in range(L):
                pos = i * L + T
                st["clock"] += pre[T]; advance(st["clock"])
                preds = []
                for d, hi in hs:
                    Tt, nt = T + d, i
                    if Tt >= L:
                        if not nxt: continue
                        Tt -= L; nt = i + 1
                    if perfect: ids = tk[nt, Tt]
                    else:
                        ids = P[nt, Tt, hi, :fetch_count(cfg, T)]; ids = ids[ids != 255]
                    if len(ids): preds.append(([Tt * E + int(e) for e in ids], pos + d))
                run_layer(pos, [T * E + int(e) for e in tk[i, T]], lambda kk: ex1, preds)
        seqs.append(dict(seq=int(s), n_prompt=npf, n_decode=n - b, ttft_ms=ttft, decode_ms=st["clock"] - t_dec, stall_prefill_ms=stall_pf, stall_decode_ms=st["stall"] - stall1, transfers_decode=eng.c["transfers"] - x0))
    all_seqs = seqs; seqs = seqs[cfg.get("skip_seqs", 0):]                # warm-up sequences are replayed but not counted
    nd = sum(q["n_decode"] for q in seqs); dec_ms = sum(q["decode_ms"] for q in seqs)
    stats = eng.stats()
    out = {kk: v for kk, v in cfg.items() if kk not in ("pre", "prefill", "fixed", "preload")}
    out.update(ms_per_token=dec_ms / max(nd, 1), stall_ms_per_token=sum(q["stall_decode_ms"] for q in seqs) / max(nd, 1),
               loading_share=sum(q["stall_decode_ms"] for q in seqs) / max(dec_ms, 1e-9), ttft_ms=float(np.mean([q["ttft_ms"] for q in seqs])) if seqs else 0.0,
               transfers_per_token=sum(q["transfers_decode"] for q in seqs) / max(nd, 1), mb_per_token=sum(q["transfers_decode"] for q in seqs) * cfg["expert_mb"] / max(nd, 1),
               hit_rate=stats["hit_rate"], source=stats["source"], pred_accuracy=stats["pred_accuracy"], fetch_rate=stats["fetch_rate"], good_pred=stats["good_pred"],
               wasted_share=stats["wasted"] / max(stats["transfers"], 1), dropped=stats["dropped"], skipped=stats["skipped"], n_decode=nd)
    if cfg.get("per_seq"): out["seqs"] = seqs
    return out


# ---------------------------------------------------------------- loading
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "eval"))
import protocol  # noqa: E402


def load_unit(short, set_name, tags=("warm", "baselines"), order=None, limit_seqs=None, warm_last=False, out_cap=None):
    """Fill G with one (model, prompt set): the trace, every dump found for it, and the profile if present.
    order / limit_seqs / warm_last select and order sequences the way runtime/run.py runs them (the set's last
    prompt first as warm-up, then the first `limit_seqs` prompts)."""
    import json
    z = np.load(os.path.join(ROOT, "traces", f"{short}__{set_name}.npz"))
    meta = json.loads(str(z["meta"]))
    seq, phase = z["seq_id"], z["phase"]
    tk = z["topk"].astype(np.int64) if "topk" in z else None
    idx = None
    if warm_last or limit_seqs is not None or order is not None or out_cap is not None:
        ids = list(order) if order is not None else list(range(int(seq.max()) + 1))[:limit_seqs]
        if warm_last: ids = [int(seq.max())] + ids
        def rows_of(s):                                              # with an output cap of c tokens the run makes c - 1 decode steps
            r = np.flatnonzero(seq == s)
            if out_cap is None: return r
            npf = int((phase[r] == 0).sum()); return r[:npf + max(out_cap - 1, 0)]
        parts = [rows_of(s) for s in ids]
        idx = np.concatenate(parts)
        new_seq = np.concatenate([np.full(len(r), j) for j, r in enumerate(parts)])
    sel = (lambda a: a[idx]) if idx is not None else (lambda a: a)
    G.clear()
    G.update(tk=sel(tk), seq=new_seq if idx is not None else seq, phase=sel(phase), L=meta["num_moe_layers"], E=meta["num_experts"], k=meta["topk"],
             pred={}, horizons={}, meta=meta, expert_mb=meta["expert_bytes"] / 1e6)
    for tag in tags:
        p = os.path.join(ROOT, "traces", "predictions", f"{short}__{set_name}__{tag}.npz")
        if not os.path.exists(p): continue
        d = np.load(p)
        for name in d.files:
            if name in ("horizons", "seq_id", "phase", "sets"): continue
            G["pred"][f"{tag}/{name}"] = sel(d[name]); G["horizons"][f"{tag}/{name}"] = d["horizons"].tolist()
    p = os.path.join(protocol.RESULTS, f"profile_{short}.json")
    G["profile"] = json.load(open(p)) if os.path.exists(p) else None
    return G


def base_cfg(link_gb_s=None, compute_scale=1.0, prefill=True):
    """Timing part of a configuration from the model's profile."""
    pr = G["profile"]; assert pr is not None, "no profile: run runtime/profile_compute.py for this model"
    return dict(pre=pr["pre"], ex1=pr["ex1"], prefill=pr["prefill"] if prefill else None, expert_mb=G["expert_mb"], overhead_ms=0.0,
                gb_per_s=link_gb_s or pr["profiled"]["link_gb_s"], compute_scale=compute_scale)


def from_run_config(c, base):
    """A runtime/eval configuration (eval/configs.py) -> a replay configuration."""
    cfg = dict(base, name=c["name"], caps=c["caps"], policy=c["policy"], nchunks=c["nchunks"], reorder=c["reorder"], clear_stale=c["clear_stale"], fixed=c.get("fixed", ()))
    pc = c.get("pred")
    if pc is None: cfg.update(pred="none", horizons=[])
    elif pc["kind"] == "perfect": cfg.update(pred="perfect", horizons=pc["horizons"], m=G["k"])
    elif pc["kind"] == "dump": cfg.update(pred=f"{pc['tag']}/{pc['array']}", horizons=pc["horizons"], m=pc.get("m") or G["k"])
    elif pc["kind"] == "gate_inline": cfg.update(pred="warm/gate", horizons=list(range(1, max(pc["horizons"]) + 1)), m=G["k"])
    elif pc["kind"] == "tables_inline": cfg.update(pred="cold/tables", horizons=pc["horizons"], m=G["k"])
    if "fetch" in c or "protect" in c: cfg.update(fetch_n=c.get("fetch") or {}, protect_n=c.get("protect") or {})   # per-lead counts (suite "av")
    return cfg


def available(cfg):
    p = cfg["pred"]
    if p in ("none", "perfect"): return True
    if p not in G["pred"]: return False
    hs = G["horizons"][p]
    return all(d in hs and not (G["pred"][p][:, :, hs.index(d)] == 255).all() for d in cfg["horizons"])


def self_checks(base, limit=3000):
    """The checks of the 2026-11-15 plan (step 4), on the engine-driven replay. Raises on failure.
      1 unlimited cache, warm            -> decode time = pure compute
      2 k slots, no prediction, no reorder -> pure compute + L * k transfers per token
      3 perfect prediction, infinitely fast link -> pure compute
      4 bytes moved = experts transferred * expert size (by construction of mb_per_token; checked via chunk count)
      5 a larger cache or a faster link never makes a policy slower (LRU, no prediction and perfect prediction)
    """
    L, E, k = G["L"], G["E"], G["k"]
    b = dict(base, limit=limit, prefill=None, policy="lru", nchunks=1, reorder=False, clear_stale=True, pred="none", horizons=[])
    comp = sum(b["pre"]) * b.get("compute_scale", 1.0) + L * k * b["ex1"] * b.get("compute_scale", 1.0)
    tx = b["overhead_ms"] + b["expert_mb"] / b["gb_per_s"]
    r = simulate(dict(b, caps=L * E, preload=range(L * E))); assert abs(r["ms_per_token"] - comp) < 1e-6 * comp, ("full cache", r["ms_per_token"], comp)
    r = simulate(dict(b, caps=k)); assert abs(r["ms_per_token"] - (comp + L * k * tx)) < 1e-6 * comp, ("no cache", r["ms_per_token"], comp + L * k * tx)
    assert abs(r["transfers_per_token"] - L * k) < 1e-9 and abs(r["mb_per_token"] - L * k * b["expert_mb"]) < 1e-6
    r = simulate(dict(b, caps=4 * k, pred="perfect", horizons=[1], gb_per_s=1e12, reorder=True)); assert abs(r["ms_per_token"] - comp) < 1e-6 * comp, ("perfect", r["ms_per_token"], comp)
    viol = 0
    for pred, hs in (("none", []), ("perfect", [1])):
        for reorder, nch in ((False, 1), (True, 3)):
            ts = [simulate(dict(b, caps=int(c * L * E), pred=pred, horizons=hs, reorder=reorder, nchunks=nch))["ms_per_token"] for c in (0.125, 0.25, 0.5, 0.75)]
            viol += sum(y > x * (1 + 1e-9) for x, y in zip(ts, ts[1:]))
            ts = [simulate(dict(b, caps=int(0.25 * L * E), pred=pred, horizons=hs, reorder=reorder, nchunks=nch, gb_per_s=g))["ms_per_token"] for g in (4, 16, 25, 32)]
            viol += sum(y > x * (1 + 1e-9) for x, y in zip(ts, ts[1:]))
    assert viol == 0, f"{viol} monotonicity violations"
    return dict(compute_ms=comp, transfer_ms=tx, on_demand_ms=comp + L * k * tx)


# ---------------------------------------------------------------- two tiers: SSD -> RAM cache -> GPU cache (plan.md WP-I / E10)
def simulate2(cfg):
    """Experts start on the SSD. A RAM cache of `caps_ram` experts sits between the SSD and the GPU; an expert
    must be in RAM before it can be copied to the GPU. Two engines (runtime/engine.py), one per tier:
      SSD link   up to `ssd_streams` reads in flight at once. With `ssd_table` {streams: ms per read}, the
                 reads in flight share the drive: with n in flight each progresses at 1 / ms(n) per ms (ms(n)
                 interpolated from the measured table), so a lone read is as fast as the 1-stream measurement
                 and n together take the n-stream time. Without the table every read takes `ssd_ms`.
      GPU link   one chunk at a time, as in simulate(); a request whose expert is not in RAM yet is passed
                 over (its SSD read is requested) and the link serves the next request whose source is ready
    Predictions at `horizons` ask for the expert on the GPU (through RAM); predictions at `ram_horizons` only
    bring it into RAM. Mirrors runtime/offload.py's two-tier mode. Prefill only warms both caches."""
    tk, seq, phase = G["tk"], G["seq"], G["phase"]
    L, E, k = G["L"], G["E"], G["k"]
    pred = cfg.get("pred", "none"); perfect = pred == "perfect"; P = G["pred"].get(pred)
    hidx = (lambda d: G["horizons"][pred].index(d)) if P is not None else (lambda d: None)
    ghs = [(d, hidx(d)) for d in cfg.get("horizons", [])] if pred != "none" else []
    rhs = [(d, hidx(d)) for d in cfg.get("ram_horizons", [])] if pred != "none" else []
    cs = cfg.get("compute_scale", 1.0); pre = [x * cs for x in cfg["pre"]]; ex1 = cfg["ex1"] * cs
    nch = cfg.get("nchunks", 1); tchunk = cfg["overhead_ms"] + cfg["expert_mb"] / nch / cfg["gb_per_s"]
    m, mr = cfg.get("m", k), cfg.get("m_ram", k)
    tab = cfg.get("ssd_table")
    if tab:
        tab = {int(P): float(v) for P, v in tab.items()}; xs = sorted(tab); ys = [tab[P] for P in xs]
        ts_of = lambda n: float(np.interp(n, xs, ys)) if n <= xs[-1] else ys[-1] * n / xs[-1]
    else: ts_of = lambda n: cfg["ssd_ms"]
    gpu = Engine(L, E, k, cfg["caps"], policy=cfg.get("policy", "lru"), nchunks=nch, clear_stale=cfg.get("clear_stale", True))
    ram = Engine(L, E, k, cfg["caps_ram"], policy="lru", nchunks=1, clear_stale=True, streams=cfg.get("ssd_streams", 1))
    N = min(len(tk), cfg.get("limit") or len(tk))
    st = dict(clock=0.0, gfin=None, gkey=None, stall=0.0, slast=0.0); sfly = []   # sfly: [share of the read still to do, request]

    def sprog(t):                                       # move the reads in flight forward to time t
        if not sfly: st["slast"] = t
        elif t > st["slast"]:
            d = (t - st["slast"]) / ts_of(len(sfly))
            for e in sfly: e[0] -= d
            st["slast"] = t

    def sadd(t, r): sprog(t); sfly.append([1.0, r])

    def ready(r):
        if r.key in ram.slot: return True
        ram.request(r.key, r.want, r.hi)
        return False

    def kick(t):
        while True:
            job = ram.next_chunk()
            if job is None: break
            sadd(t, job[0])
        if st["gfin"] is None:
            job = gpu.next_chunk(ready)
            if job is not None:
                st["gfin"] = t + tchunk; st["gkey"] = job[0].key; ram.pinned.add(job[0].key)
            while True:                                 # ready() may have queued SSD reads
                job = ram.next_chunk()
                if job is None: break
                sadd(t, job[0])

    def next_event():
        fs = st["slast"] + max(0.0, min(e[0] for e in sfly)) * ts_of(len(sfly)) if sfly else float("inf"); fg = st["gfin"] if st["gfin"] is not None else float("inf")
        return min(fs, fg)

    def advance(t):
        while True:
            f = next_event()
            if f > t or f == float("inf"): return
            if st["gfin"] is not None and st["gfin"] <= f:
                ram.pinned.discard(st["gkey"]); st["gfin"] = None
                key = gpu.chunk_done()
                if key is not None: ram.done(key)
            else:
                sprog(f); i = min(range(len(sfly)), key=lambda j: sfly[j][0]); _, r = sfly.pop(i); ram.chunk_done(r)
            kick(f)

    def drain(eng, keys):                                # no time passes
        while True:
            job = eng.next_chunk()
            if job is None:
                for kk in keys: eng.done(kk)
                job = eng.next_chunk()
                if job is None: break
            eng.chunk_done(job[0]) if eng.streams > 1 else eng.chunk_done()
        for kk in keys: eng.done(kk)

    def warm(pos, keys):
        advance(float("inf"))                           # let queued transfers land (the clock does not move)
        gpu.set_pos(pos); ram.set_pos(pos)
        miss = gpu.need(pos, keys); ram.need(pos, miss)
        drain(ram, miss); drain(gpu, keys)

    nd = 0; x0 = s0 = 0
    for n in range(N):
        if phase[n] == 0:
            if n == 0 or seq[n - 1] != seq[n]: gpu.new_sequence(); ram.new_sequence()
            for T in range(L): warm(n * L + T, [T * E + int(e) for e in tk[n, T]])
            continue
        if nd == 0: x0, s0 = gpu.c["transfers"], ram.c["transfers"]
        nd += 1
        nxt = n + 1 < N and seq[n + 1] == seq[n]
        for T in range(L):
            pos = n * L + T
            st["clock"] += pre[T]; advance(st["clock"])
            gpu.set_pos(pos); ram.set_pos(pos)
            keys = [T * E + int(e) for e in tk[n, T]]
            miss = gpu.need(pos, keys); ram.need(pos, miss)
            for hs_, to_gpu, mm in ((ghs, True, m), (rhs, False, mr)):
                for d, hi in hs_:
                    Tt, nt = T + d, n
                    if Tt >= L:
                        if not nxt: continue
                        Tt -= L; nt = n + 1
                    ids = tk[nt, Tt] if perfect else P[nt, Tt, hi, :mm]
                    ids = ids[ids != 255]
                    pk = [Tt * E + int(e) for e in ids]
                    if to_gpu: gpu.prefetch(pk, pos + d)
                    ram.prefetch([kk for kk in pk if kk not in gpu.slot], pos + d)
            kick(st["clock"])
            todo = list(keys)
            while todo:
                rdy = [kk for kk in todo if gpu.resident(kk)]
                if not rdy:
                    f = next_event(); assert f < float("inf"), "stalled with both links idle"
                    t0 = st["clock"]; st["clock"] = max(st["clock"], f); advance(st["clock"]); st["stall"] += st["clock"] - t0
                    continue
                for kk in rdy:
                    st["clock"] += ex1; todo.remove(kk)
                for kk in rdy: gpu.done(kk); ram.done(kk)
                kick(st["clock"]); advance(st["clock"])
    gs, rs = gpu.stats(), ram.stats()
    out = {kk: v for kk, v in cfg.items() if kk not in ("pre", "prefill")}
    out.update(ms_per_token=st["clock"] / max(nd, 1), stall_ms_per_token=st["stall"] / max(nd, 1), gpu_transfers_per_token=(gpu.c["transfers"] - x0) / max(nd, 1),
               ssd_reads_per_token=(ram.c["transfers"] - s0) / max(nd, 1), hit_rate=gs["hit_rate"], source=gs["source"],
               ram_source=rs["source"], ram_hit_rate=rs["hit_rate"], n_decode=nd)
    return out
