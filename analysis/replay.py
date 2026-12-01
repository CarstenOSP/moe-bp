"""Timing-aware replay: turns prediction dumps into time per token (plan.md steps 3-5, single tier RAM->GPU).

Models what the crude cost model in headroom.py leaves out:
  lead time        a prefetch only helps if its transfer finishes before the layer needs the expert;
  link contention  one transfer at a time on the link, FIFO, demand fetches jump the queue;
  cache capacity   the GPU holds `cap` experts (all layers together), LRU eviction, with experts predicted
                   for a layer that has not run yet protected from eviction.

Per layer T of a decode token:
  1. attention + router run (half of the layer's compute time); the true set of layer T is then known;
  2. predictions made FROM layer T are issued: for each horizon d acted on, the top m predicted experts of
     layer T+d (of the next token when T+d >= L) that are neither resident nor already requested are queued;
  3. true experts of layer T that are not resident are demand-fetched; the layer stalls until all are there;
  4. the experts run (the other half of the layer's compute time).
Prefill tokens only warm the cache (no time, no predictions), as they warm the predictor tables.

Two tiers (--two-tier, `simulate2`): experts start on SSD; a RAM cache of limited size sits between the SSD
and the GPU; an expert must be in RAM before it can be copied to the GPU. There are two links (SSD->RAM and
RAM->GPU), each one transfer at a time, running in parallel. Predictions at the "GPU horizons" request the
expert on the GPU (through RAM if needed); predictions at the "RAM horizons" only bring it into RAM. With
the RAM cache holding every expert, the two-tier replay reproduces the single-tier one exactly (checked).

Inputs: the traces, prediction dumps from `predictors/combiner.py --dump-predictions`, and constants:
compute per token (measured earlier on an RTX A6000, split evenly over layers; per-layer times are not
measured yet) and the RAM->GPU transfer time (results/timing_transfer.json from analysis/measure_timing.py).
The SSD->RAM read time is in the same file (measure_timing.py --ssd-file).
Not modelled: batching, compute/transfer interference, parallel SSD reads, the predictor's own time (1-2 us).
"""
import argparse, json, glob, os, sys, time
from collections import OrderedDict, deque
from multiprocessing import get_context
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headroom import load, true_topk  # noqa: E402

COMPUTE_MS = {"OLMoE-1B-7B-0924": 16.1, "DeepSeek-V2-Lite": 28.3}     # per decode token, experts resident, RTX A6000
EXPERT_MB = {"OLMoE-1B-7B-0924": 12.6, "DeepSeek-V2-Lite": 17.3}
# predictor name -> (dump tag, array in the dump)
PREDICTORS = {"heuristic": ("default", "heur"), "ladder+heuristic": ("ladder", "combiner"), "votes+heuristic (default)": ("default", "combiner"),
              "corrected heuristic": ("lms", "corrected"), "corrected+votes": ("lms", "combiner")}
G = {}


def simulate(cfg):
    tk, seq, phase = G["tk"], G["seq"], G["phase"]
    L, E, k = G["L"], G["E"], G["k"]
    pred, m, cap, tx = cfg["pred"], cfg["m"], cfg["cap"], cfg["tx"]
    P = G["pred"].get(pred); perfect = pred == "perfect"
    hs = [(d, G["horizons"].index(d)) for d in cfg["horizons"]] if pred != "none" else []
    t_half = cfg["compute_ms"] / L / 2.0
    N = min(len(tk), cfg.get("limit") or len(tk))
    cache = OrderedDict()            # key = layer * E + expert -> position (token * L + layer) it is wanted for
    if cap >= L * E:
        for key in range(L * E): cache[key] = -1
    status = {}                      # requested, not yet resident: key -> position it is wanted for
    queue = deque(); infl = None     # infl = [key, finish time]
    fresh = set()                    # prefetched, resident, not used yet
    clock = stall = 0.0; pos = 0
    n_dec = transfers = wasted = skipped = dropped = 0
    src = dict(cached=0, prefetched=0, late=0, demand=0)

    def start_next(t):
        nonlocal infl, transfers, dropped
        while queue:
            key = queue.popleft()
            if status[key] < pos:                      # its layer already ran: drop the request
                del status[key]; dropped += 1; continue
            infl = [key, t + tx]; transfers += 1; return
        infl = None

    def insert(key, want, force):
        nonlocal wasted, skipped
        if len(cache) >= cap:
            victim = None
            for kk, w in cache.items():                # least recently used first
                if w < pos: victim = kk; break
            if victim is None:
                if not force: skipped += 1; return
                for kk, w in cache.items():
                    if w != pos: victim = kk; break
            if victim is not None:
                del cache[victim]
                if victim in fresh: fresh.discard(victim); wasted += 1
        cache[key] = want
        if not force: fresh.add(key)

    def advance(t):
        while infl is not None and infl[1] <= t:
            key, fin = infl
            insert(key, status.pop(key), False); start_next(fin)

    for n in range(N):
        dec = phase[n] == 1
        if not dec:                                    # prefill: warm the cache only
            for T in range(L):
                pos = n * L + T
                for e in tk[n, T]:
                    key = T * E + int(e)
                    if key in cache: cache.move_to_end(key)
                    elif key not in status: insert(key, pos, True)
            continue
        n_dec += 1
        nxt = n + 1 < N and seq[n + 1] == seq[n]
        for T in range(L):
            pos = n * L + T
            clock += t_half; advance(clock)            # attention + router
            for d, hi in hs:                           # predictions made from this layer
                Tt, nt = T + d, n
                if Tt >= L:
                    if not nxt: continue
                    Tt -= L; nt = n + 1
                if perfect: ids = tk[nt, Tt]
                else:
                    ids = P[nt, Tt, hi, :m]
                    if ids[0] == 255: continue
                want = nt * L + Tt
                for e in ids:
                    key = Tt * E + int(e)
                    if key in cache:
                        if cache[key] < want: cache[key] = want
                        cache.move_to_end(key)
                    elif key in status:
                        if status[key] < want: status[key] = want
                    else:
                        status[key] = want; queue.append(key)
                        if infl is None: start_next(clock)
            missing = []
            for e in tk[n, T]:                         # what the layer needs
                key = T * E + int(e)
                if key in cache:
                    cache[key] = pos; cache.move_to_end(key)
                    if key in fresh: fresh.discard(key); src["prefetched"] += 1
                    else: src["cached"] += 1
                else: missing.append(key)
            if missing:
                t0 = clock; front = []
                for key in missing:
                    if key in status:
                        src["late"] += 1
                        if not (infl is not None and infl[0] == key):
                            queue.remove(key); front.append(key)
                    else:
                        src["demand"] += 1; front.append(key)
                    status[key] = pos
                queue.extendleft(reversed(front))
                if infl is None: start_next(clock)
                remaining = set(missing)
                while remaining:
                    key, fin = infl
                    if fin > clock: clock = fin
                    insert(key, status.pop(key), key in remaining)
                    remaining.discard(key); start_next(fin)
                stall += clock - t0
            clock += t_half                            # experts run
    need = n_dec * L * k
    return dict(cfg, ms_per_token=clock / n_dec, stall_ms_per_token=stall / n_dec, transfers_per_token=transfers / n_dec,
                mb_per_token=transfers * cfg["expert_mb"] / n_dec, wasted_share=(wasted + len(fresh)) / max(transfers, 1),
                dropped_per_token=dropped / n_dec, skipped_per_token=skipped / n_dec, source={kk: v / need for kk, v in src.items()})


def simulate2(cfg):
    """Two tiers: SSD -> RAM cache -> GPU cache. See the module docstring."""
    tk, seq, phase = G["tk"], G["seq"], G["phase"]
    L, E, k = G["L"], G["E"], G["k"]
    pred, m, mr, cap, capr, tx, ts = cfg["pred"], cfg["m"], cfg["m_ram"], cfg["cap"], cfg["cap_ram"], cfg["tx"], cfg["ts"]
    P = G["pred"].get(pred); perfect = pred == "perfect"
    ghs = [(d, G["horizons"].index(d)) for d in cfg["horizons"]] if pred != "none" else []
    rhs = [(d, G["horizons"].index(d)) for d in cfg["ram_horizons"]] if pred != "none" else []
    t_half = cfg["compute_ms"] / L / 2.0
    N = min(len(tk), cfg.get("limit") or len(tk))
    gpu, ram = OrderedDict(), OrderedDict()   # key -> position it is wanted for; least recently used first
    if cap >= L * E:
        for key in range(L * E): gpu[key] = -1
    if capr >= L * E:
        for key in range(L * E): ram[key] = -1
    gstat = {}                                # wanted on the GPU, not there yet: key -> position
    rstat = {}                                # being read from SSD (queued or in flight): key -> [position, continue to GPU]
    gq, sq = deque(), deque(); ginf = sinf = None
    fresh = set(); remaining = set()
    clock = stall = 0.0; pos = 0
    n_dec = gtrans = strans = wasted = dropped = 0
    src = dict(cached=0, prefetched=0, late=0, ram=0, ssd=0)

    def insert(cache, capacity, key, want, force, is_gpu):
        nonlocal wasted
        if len(cache) >= capacity:
            victim = None
            for kk, w in cache.items():
                if w < pos: victim = kk; break
            if victim is None:
                if not force: return False
                for kk, w in cache.items():
                    if w != pos: victim = kk; break
            if victim is not None:
                del cache[victim]
                if is_gpu and victim in fresh: fresh.discard(victim); wasted += 1
        cache[key] = want
        if is_gpu and not force: fresh.add(key)
        return True

    def start_ssd(t):
        nonlocal sinf, strans, dropped
        while sq:
            key = sq.popleft()
            if rstat[key][0] < pos:                    # its layer already ran
                if rstat.pop(key)[1]: gstat.pop(key, None)
                dropped += 1; continue
            sinf = [key, t + ts]; strans += 1; return
        sinf = None

    def start_gpu(t):
        nonlocal ginf, gtrans, dropped
        while gq:
            key = gq.popleft()
            want = gstat[key]
            if want < pos:
                del gstat[key]; dropped += 1; continue
            if key not in ram:                         # evicted from RAM while it waited: read it again
                if key in rstat:
                    rstat[key][1] = True
                else:
                    rstat[key] = [want, True]
                    if want == pos: sq.appendleft(key)
                    else: sq.append(key)
                    if sinf is None: start_ssd(t)
                continue
            ginf = [key, t + tx]; gtrans += 1; return
        ginf = None

    def complete(which):
        if which == 0:                                 # SSD read done: the expert is in RAM
            key, fin = sinf
            want, to_gpu = rstat.pop(key)
            ok = insert(ram, capr, key, want, to_gpu, False)
            if to_gpu and key in gstat and ok:
                if gstat[key] == pos: gq.appendleft(key)
                else: gq.append(key)
                if ginf is None: start_gpu(fin)
            start_ssd(fin)
        else:                                          # copy to the GPU done
            key, fin = ginf
            force = key in remaining
            insert(gpu, cap, key, gstat.pop(key), force, True)
            remaining.discard(key); start_gpu(fin)

    def advance(t):
        while True:
            fs = sinf[1] if sinf is not None else float("inf")
            fg = ginf[1] if ginf is not None else float("inf")
            if min(fs, fg) > t: return
            complete(0 if fs < fg else 1)

    for n in range(N):
        dec = phase[n] == 1
        if not dec:                                    # prefill: warm both caches
            for T in range(L):
                pos = n * L + T
                for e in tk[n, T]:
                    key = T * E + int(e)
                    if key in gpu: gpu.move_to_end(key)
                    elif key not in gstat: insert(gpu, cap, key, pos, True, True)
                    if key in ram: ram.move_to_end(key)
                    elif key not in rstat: insert(ram, capr, key, pos, True, False)
            continue
        n_dec += 1
        nxt = n + 1 < N and seq[n + 1] == seq[n]
        for T in range(L):
            pos = n * L + T
            clock += t_half; advance(clock)
            for hs_, to_gpu, mm in ((ghs, True, m), (rhs, False, mr)):
                for d, hi in hs_:
                    Tt, nt = T + d, n
                    if Tt >= L:
                        if not nxt: continue
                        Tt -= L; nt = n + 1
                    if perfect: ids = tk[nt, Tt]
                    else:
                        ids = P[nt, Tt, hi, :mm]
                        if ids[0] == 255: continue
                    want = nt * L + Tt
                    for e in ids:
                        key = Tt * E + int(e)
                        if key in gpu:
                            if to_gpu:
                                if gpu[key] < want: gpu[key] = want
                                gpu.move_to_end(key)
                        elif to_gpu:
                            if key in gstat:
                                if gstat[key] < want: gstat[key] = want
                                if key in rstat and rstat[key][0] < want: rstat[key][0] = want
                            elif key in ram:
                                gstat[key] = want
                                if ram[key] < want: ram[key] = want
                                ram.move_to_end(key); gq.append(key)
                                if ginf is None: start_gpu(clock)
                            else:
                                gstat[key] = want
                                if key in rstat:
                                    r = rstat[key]; r[1] = True
                                    if r[0] < want: r[0] = want
                                else:
                                    rstat[key] = [want, True]; sq.append(key)
                                    if sinf is None: start_ssd(clock)
                        elif key in ram:
                            if ram[key] < want: ram[key] = want
                            ram.move_to_end(key)
                        elif key in rstat:
                            if rstat[key][0] < want: rstat[key][0] = want
                        else:
                            rstat[key] = [want, False]; sq.append(key)
                            if sinf is None: start_ssd(clock)
            missing = []
            for e in tk[n, T]:
                key = T * E + int(e)
                if key in gpu:
                    gpu[key] = pos; gpu.move_to_end(key)
                    if key in ram: ram.move_to_end(key)
                    if key in fresh: fresh.discard(key); src["prefetched"] += 1
                    else: src["cached"] += 1
                else: missing.append(key)
            if missing:
                t0 = clock; gfront, sfront = [], []
                for key in missing:
                    if key in gstat:
                        src["late"] += 1; gstat[key] = pos
                        if ginf is not None and ginf[0] == key: continue
                        if key in rstat:
                            r = rstat[key]; r[0] = pos; r[1] = True
                            if not (sinf is not None and sinf[0] == key): sq.remove(key); sfront.append(key)
                        else:
                            gq.remove(key); gfront.append(key)
                            if key in ram: ram[key] = pos
                    else:
                        gstat[key] = pos
                        if key in ram:
                            src["ram"] += 1; ram[key] = pos; ram.move_to_end(key); gfront.append(key)
                        else:
                            src["ssd"] += 1
                            if key in rstat:
                                r = rstat[key]; r[0] = pos; r[1] = True
                                if not (sinf is not None and sinf[0] == key): sq.remove(key); sfront.append(key)
                            else:
                                rstat[key] = [pos, True]; sfront.append(key)
                gq.extendleft(reversed(gfront)); sq.extendleft(reversed(sfront))
                if ginf is None: start_gpu(clock)
                if sinf is None: start_ssd(clock)
                remaining.update(missing)
                while remaining:
                    fs = sinf[1] if sinf is not None else float("inf")
                    fg = ginf[1] if ginf is not None else float("inf")
                    f = min(fs, fg)
                    assert f < float("inf"), "stalled with both links idle"
                    if f > clock: clock = f
                    complete(0 if fs < fg else 1)
                stall += clock - t0
            clock += t_half
    need = n_dec * L * k
    return dict(cfg, ms_per_token=clock / n_dec, stall_ms_per_token=stall / n_dec, gpu_transfers_per_token=gtrans / n_dec,
                ssd_reads_per_token=strans / n_dec, wasted_share=(wasted + len(fresh)) / max(gtrans, 1),
                dropped_per_token=dropped / n_dec, source={kk: v / need for kk, v in src.items()})


def run_two_tier(args, base, model, preds, L, E, k, comp, tx, ts):
    # ---- self-checks
    chk = dict(base, ts=ts, limit=min(3000, args.limit or 3000), m=k, m_ram=k, ram_horizons=[])
    for p, hs in [("none", []), (preds[0], [1]), (preds[min(2, len(preds) - 1)], [1, 8])]:
        a = simulate(dict(chk, pred=p, cap=L * E // 4, horizons=hs))["ms_per_token"]
        b = simulate2(dict(chk, pred=p, cap=L * E // 4, cap_ram=L * E, horizons=hs))["ms_per_token"]
        assert abs(a - b) < 1e-9, (p, hs, a, b)
    r = simulate2(dict(chk, pred="none", cap=k, cap_ram=k, horizons=[])); od2 = comp + L * (k * ts + tx)
    assert abs(r["ms_per_token"] - od2) < 1e-6, (r["ms_per_token"], od2)
    r = simulate2(dict(chk, pred="perfect", cap=4 * k, cap_ram=8 * k, horizons=[1], ram_horizons=[4], tx=0.0, ts=0.0))
    assert abs(r["ms_per_token"] - comp) < 1e-6, r
    print(f"two-tier self-checks passed: RAM holding everything = the single-tier replay; no caches = compute + {L * (k * ts + tx):.1f} ms; "
          f"perfect prediction on infinitely fast links = compute")

    b2 = dict(base, ts=ts)
    ghsets = [[1], [1, 8]]
    rhsets = [[], [2], [4], [8], [4, 8]]
    jobs = [dict(b2, pred="none", cap=k, cap_ram=k, horizons=[], ram_horizons=[], m=k, m_ram=k, sweep="on-demand")]
    for c in args.gpu_cache:
        for cr in args.ram_cache:
            caps = dict(cap=int(round(c * L * E)), cap_ram=int(round(cr * L * E)), cache=c, ram_cache=cr, sweep="main")
            jobs.append(dict(b2, **caps, pred="none", horizons=[], ram_horizons=[], m=k, m_ram=k))
            for p in preds:
                for g in ghsets:
                    for rh in (rhsets if cr < 1.0 else [[]]):
                        for mr in ([k] if (p == "perfect" or not rh) else [k, 2 * k]):
                            jobs.append(dict(b2, **caps, pred=p, horizons=g, ram_horizons=rh, m=k, m_ram=mr))
    t0 = time.time()
    with get_context("fork").Pool(min(args.workers, len(jobs))) as pool:
        res = pool.map(simulate2, jobs, chunksize=1)
    print(f"replayed {len(jobs)} two-tier configurations in {time.time() - t0:.0f}s")
    od = res[0]["ms_per_token"]
    R = [r for r in res if r["sweep"] == "main"]
    print(f"on-demand from SSD (no caches, no prediction): {od:.1f} ms/token; compute alone: {comp} ms/token")

    def best(p, c, cr, **flt):
        rs = [r for r in R if r["pred"] == p and r["cache"] == c and r["ram_cache"] == cr and all(r[a] == b for a, b in flt.items())]
        return min(rs, key=lambda r: r["ms_per_token"])
    lab = lambda hs: ",".join(map(str, hs)) or "-"
    for c in args.gpu_cache:
        print(f"\nGPU cache {c:.0%}: ms per token, best policy per predictor (GPU horizons / RAM horizons / experts per RAM prediction)")
        print(f"{'predictor':28s} " + " ".join(f"{'RAM ' + format(cr, '.0%'):>26s}" for cr in args.ram_cache))
        for p in ["none"] + preds:
            cells = []
            for cr in args.ram_cache:
                b = best(p, c, cr); pol = "" if p == "none" else f" (g={lab(b['horizons'])} r={lab(b['ram_horizons'])} m={b['m_ram']})"
                cells.append(f"{b['ms_per_token']:6.1f}{pol:>20s}")
            print(f"{p:28s} " + " ".join(cells))
    c0 = args.gpu_cache[0]; cr0 = args.ram_cache[0]
    print(f"\neffect of the RAM horizon at GPU cache {c0:.0%}, RAM cache {cr0:.0%}; GPU horizon d=1 (ms per token, k / 2k experts per RAM prediction)")
    print(f"{'predictor':28s} " + " ".join(f"{'RAM d=' + lab(rh):>14s}" for rh in rhsets))
    for p in preds:
        row = []
        for rh in rhsets:
            rs = {r["m_ram"]: r["ms_per_token"] for r in R if r["pred"] == p and r["cache"] == c0 and r["ram_cache"] == cr0 and r["horizons"] == [1] and r["ram_horizons"] == rh}
            row.append(f"{rs[k]:6.1f}/{rs.get(2 * k, float('nan')):6.1f}")
        print(f"{p:28s} " + " ".join(row))
    print(f"\nwhere the needed experts came from at GPU cache {c0:.0%}, RAM cache {cr0:.0%}, best policy (share of needed experts) and SSD reads per token")
    for p in ["none"] + preds:
        b = best(p, c0, cr0); s_ = b["source"]
        print(f"{p:28s} on GPU {s_['cached']:.3f}  prefetched in time {s_['prefetched']:.3f}  requested but late {s_['late']:.3f}  "
              f"fetched from RAM {s_['ram']:.3f}  fetched from SSD {s_['ssd']:.3f}   SSD reads/token {b['ssd_reads_per_token']:.1f}")

    json.dump(dict(args=vars(args), constants=dict(compute_ms=comp, transfer_ms=tx, ssd_read_ms=ts), on_demand_ms=od, results=res),
              open(f"{args.out}/replay2_{model}.json", "w"), indent=1, default=float)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for p in ["none"] + preds:
        axs[0].plot([cr * 100 for cr in args.ram_cache], [best(p, c0, cr)["ms_per_token"] for cr in args.ram_cache], "o-", label="caches only" if p == "none" else p)
    axs[0].axhline(comp, color="gray", ls=":", label="compute only")
    axs[0].set_xlabel("RAM cache (% of routed experts)"); axs[0].set_ylabel("ms per decode token"); axs[0].set_title(f"{model}: two tiers, GPU cache {c0:.0%}, best policy")
    axs[0].legend(fontsize=7)
    x = np.arange(len(rhsets))
    for p in preds:
        axs[1].plot(x, [best(p, c0, cr0, horizons=[1], ram_horizons=rh)["ms_per_token"] for rh in rhsets], "o-", label=p)
    axs[1].axhline(best("none", c0, cr0)["ms_per_token"], color="gray", ls=":", label="caches only")
    axs[1].set_xticks(x); axs[1].set_xticklabels([lab(rh) for rh in rhsets]); axs[1].set_xlabel("RAM horizons acted on (GPU horizon d=1)")
    axs[1].set_ylabel("ms per decode token"); axs[1].set_title(f"GPU cache {c0:.0%}, RAM cache {cr0:.0%}"); axs[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{args.out}/replay2_{model}.png", dpi=140)
    print(f"saved {args.out}/replay2_{model}.json and .png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", default=sorted(glob.glob("traces/OLMoE*__*.npz")))
    ap.add_argument("--predictions", default="traces/predictions", help="directory of dumps from combiner.py --dump-predictions")
    ap.add_argument("--timing", default="results/timing_transfer.json")
    ap.add_argument("--cache", nargs="+", type=float, default=[0.125, 0.25, 0.5, 0.75], help="GPU cache as a share of all routed experts")
    ap.add_argument("--horizon-sets", nargs="+", default=["1", "2", "4", "8", "1,4", "1,8"])
    ap.add_argument("--workers", type=int, default=88)
    ap.add_argument("--limit", type=int, default=None, help="replay only the first N tokens (smoke test)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--two-tier", action="store_true", help="run the SSD -> RAM -> GPU replay instead (results/replay2_<model>.json)")
    ap.add_argument("--gpu-cache", nargs="+", type=float, default=[0.25, 0.5], help="two-tier: GPU cache sizes")
    ap.add_argument("--ram-cache", nargs="+", type=float, default=[0.5, 0.75, 1.0], help="two-tier: RAM cache sizes (1.0 = every expert in RAM)")
    args = ap.parse_args()

    tr, meta = load(args.traces)
    E, k, L = meta["num_experts"], meta["topk"], meta["num_moe_layers"]
    model = meta["model"].split("/")[-1]
    G.update(tk=true_topk(tr["logits"], k), seq=tr["seq_id"], phase=tr["phase"], L=L, E=E, k=k, pred={})
    for name, (tag, key) in PREDICTORS.items():
        path = f"{args.predictions}/{model}__{tag}.npz"
        if os.path.exists(path):
            z = np.load(path); G["pred"][name] = z[key]; G["horizons"] = z["horizons"].tolist()
            assert (z["seq_id"] == tr["seq_id"]).all(), f"{path} does not line up with the traces"
        else:
            print(f"missing {path}: skipping {name}")
    timing = json.load(open(args.timing)); fit = timing["fit"]
    mb, comp = EXPERT_MB[model], COMPUTE_MS[model]
    tx = fit["overhead_ms"] + mb / fit["gb_per_s"]     # MB / (GB/s) = ms
    base = dict(compute_ms=comp, expert_mb=mb, tx=tx, limit=args.limit)
    print(f"model={model} layers={L} experts={E} k={k}  compute {comp} ms/token ({comp / L:.2f} ms/layer)  transfer {tx:.3f} ms/expert  predictors: {list(G['pred'])}")

    # ---- self-checks (plan.md step 4), on the first 3000 tokens
    chk = dict(base, limit=min(3000, args.limit or 3000), horizons=[1], m=k)
    r = simulate(dict(chk, pred="none", cap=L * E)); assert abs(r["ms_per_token"] - comp) < 1e-6, r
    r = simulate(dict(chk, pred="none", cap=k)); assert abs(r["ms_per_token"] - (comp + L * k * tx)) < 1e-6, r
    r = simulate(dict(chk, pred="perfect", cap=4 * k, tx=0.0)); assert abs(r["ms_per_token"] - comp) < 1e-6, r
    print(f"self-checks passed: full cache = compute; no cache = compute + {L * k * tx:.1f} ms; perfect prediction on an infinitely fast link = compute")

    preds = list(G["pred"]) + ["perfect"]
    if args.two_tier:
        assert "ssd_fit" in timing, "no SSD measurement in the timing file: run measure_timing.py --ssd-file PATH"
        ts = timing["ssd_fit"]["overhead_ms"] + mb / timing["ssd_fit"]["gb_per_s"]
        print(f"SSD read {ts:.3f} ms/expert")
        os.makedirs(args.out, exist_ok=True)
        run_two_tier(args, base, model, preds, L, E, k, comp, tx, ts)
        return

    # ---- sweeps
    hsets = [[int(x) for x in s.split(",")] for s in args.horizon_sets]
    jobs = [dict(base, pred="none", cap=k, horizons=[], m=k, sweep="on-demand")]
    for c in args.cache:
        cap = int(round(c * L * E))
        jobs.append(dict(base, pred="none", cap=cap, cache=c, horizons=[], m=k, sweep="main"))
        for p in preds:
            for hs in hsets:
                for mm in ([k] if p == "perfect" else [k, 2 * k]):
                    jobs.append(dict(base, pred=p, cap=cap, cache=c, horizons=hs, m=mm, sweep="main"))
    for scale in [0.5, 2.0]:                           # link at half / double the measured rate, one cache size
        cap = int(round(0.25 * L * E))
        jobs.append(dict(base, pred="none", cap=k, horizons=[], m=k, tx=tx / scale, link=scale, sweep="on-demand-link"))
        jobs.append(dict(base, pred="none", cap=cap, cache=0.25, horizons=[], m=k, tx=tx / scale, link=scale, sweep="link"))
        for p in preds:
            for hs in [[1], [4], [1, 4]]:
                jobs.append(dict(base, pred=p, cap=cap, cache=0.25, horizons=hs, m=k, tx=tx / scale, link=scale, sweep="link"))
    t0 = time.time()
    with get_context("fork").Pool(min(args.workers, len(jobs))) as pool:
        res = pool.map(simulate, jobs, chunksize=1)
    print(f"replayed {len(jobs)} configurations in {time.time() - t0:.0f}s")
    od = next(r for r in res if r["sweep"] == "on-demand")["ms_per_token"]
    main_res = [r for r in res if r["sweep"] == "main"]
    cache_only = {r["cache"]: r["ms_per_token"] for r in main_res if r["pred"] == "none"}
    for r in res:
        if r["sweep"] in ("main", "on-demand"):
            r["speedup_vs_on_demand"] = od / r["ms_per_token"]
            if "cache" in r: r["speedup_vs_cache_only"] = cache_only[r["cache"]] / r["ms_per_token"]
    # monotonicity: a bigger cache should never be slower for the same policy
    viol = 0
    for p in preds:
        for hs in hsets:
            for mm in [k, 2 * k]:
                ts = [r["ms_per_token"] for c in args.cache for r in main_res if r["pred"] == p and r["horizons"] == hs and r["m"] == mm and r["cache"] == c]
                viol += sum(b > a + 1e-9 for a, b in zip(ts, ts[1:]))
    print(f"on-demand (no cache, no prediction): {od:.1f} ms/token; compute alone: {comp} ms/token (ceiling {od / comp:.2f}x); cache-size monotonicity violations: {viol}")

    def best(p, c):
        rs = [r for r in main_res if r["pred"] == p and r["cache"] == c]
        return min(rs, key=lambda r: r["ms_per_token"])
    print("\nms per token, best policy per predictor (horizons acted on / experts fetched per prediction)")
    print(f"{'predictor':28s} " + " ".join(f"{'cache ' + format(c, '.0%'):>22s}" for c in args.cache))
    for p in ["none"] + preds:
        cells = []
        for c in args.cache:
            b = best(p, c); pol = "" if p == "none" else f" (d={','.join(map(str, b['horizons']))} m={b['m']})"
            cells.append(f"{b['ms_per_token']:6.1f}{pol:>16s}")
        print(f"{p:28s} " + " ".join(cells))
    print("\nms per token at d=1, k experts fetched per prediction")
    for p in ["none"] + preds:
        row = []
        for c in args.cache:
            r = next(r for r in main_res if r["pred"] == p and r["cache"] == c and (p == "none" or (r["horizons"] == [1] and r["m"] == k)))
            row.append(f"{r['ms_per_token']:22.1f}")
        print(f"{p:28s} " + " ".join(row))
    c0 = 0.25 if 0.25 in args.cache else args.cache[0]
    print(f"\nms per token by horizon set at cache {c0:.0%} (k / 2k experts fetched)")
    print(f"{'predictor':28s} " + " ".join(f"{'d=' + ','.join(map(str, hs)):>13s}" for hs in hsets))
    for p in preds:
        row = []
        for hs in hsets:
            rs = {r["m"]: r["ms_per_token"] for r in main_res if r["pred"] == p and r["cache"] == c0 and r["horizons"] == hs}
            row.append(f"{rs[k]:6.1f}/{rs.get(2 * k, float('nan')):6.1f}")
        print(f"{p:28s} " + " ".join(row))
    print(f"\nlink sweep at cache 25%, k fetched (ms per token at 0.5x / 1x / 2x the measured link rate)")
    for p in ["none"] + preds:
        for hs in ([[]] if p == "none" else [[1], [4], [1, 4]]):
            def get(scale):
                pool_ = [r for r in res if r["pred"] == p and r.get("cache") == 0.25 and r["horizons"] == hs and r["m"] == k and r.get("link", 1.0) == scale
                         and r["sweep"] in (("main",) if scale == 1.0 else ("link",))]
                return pool_[0]["ms_per_token"] if pool_ else float("nan")
            print(f"{p:28s} d={','.join(map(str, hs)) or '-':5s} {get(0.5):7.1f} {get(1.0):7.1f} {get(2.0):7.1f}")

    os.makedirs(args.out, exist_ok=True)
    json.dump(dict(meta=meta, args=vars(args), constants=dict(compute_ms=comp, expert_mb=mb, transfer_ms=tx, link_fit=fit),
                   on_demand_ms=od, results=res), open(f"{args.out}/replay_{model}.json", "w"), indent=1, default=float)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for p in ["none"] + preds:
        axs[0].plot([c * 100 for c in args.cache], [od / best(p, c)["ms_per_token"] for c in args.cache], "o-", label="cache only" if p == "none" else p)
    axs[0].axhline(od / comp, color="gray", ls=":", label="compute only (ceiling)")
    axs[0].set_xlabel("GPU cache (% of routed experts)"); axs[0].set_ylabel("speedup over on-demand loading"); axs[0].set_title(f"{model}: best policy per predictor")
    axs[0].legend(fontsize=7)
    x = np.arange(len(hsets))
    for p in preds:
        axs[1].plot(x, [cache_only[c0] / min(r["ms_per_token"] for r in main_res if r["pred"] == p and r["cache"] == c0 and r["horizons"] == hs) for hs in hsets], "o-", label=p)
    axs[1].axhline(1.0, color="gray", ls=":")
    axs[1].set_xticks(x); axs[1].set_xticklabels([",".join(map(str, hs)) for hs in hsets]); axs[1].set_xlabel("horizons acted on (layers ahead)")
    axs[1].set_ylabel(f"speedup over cache only, cache {c0:.0%}"); axs[1].set_title("effect of lead (better of k / 2k fetched)"); axs[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{args.out}/replay_{model}.png", dpi=140)
    print(f"saved {args.out}/replay_{model}.json and .png")


if __name__ == "__main__":
    main()
