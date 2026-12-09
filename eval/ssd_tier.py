"""SSD tier (plan.md WP-I, E10): experts on NVMe, a RAM cache above, far-horizon predictions drive SSD -> RAM.

  python eval/ssd_tier.py --model olmoe --set dev-gsm8k            # measure + real validation + replay sweep
  python eval/ssd_tier.py --model ds-moe-16b --set promoe --no-real   # replay sweep only (needs --ssd-ms or a measurement file)

1. Measures O_DIRECT read time for one expert at 1 / 2 / 4 / 8 parallel streams on the expert file.
2. Real runtime, two-tier mode (runtime/offload.py enable_ssd): a few configurations at one memory point, and
   the two-tier replay (analysis/sim.py simulate2) of the same configurations with the measured constants.
3. Replay sweep: RAM cache 12.5-75%, SSD streams, RAM horizons up to 16, per predictor.
Writes <results>/ssd_<model>__<set>.json.
"""
import argparse, json, os, sys, threading, time
from multiprocessing import get_context
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("analysis", "eval", "runtime", "predictors"): sys.path.insert(0, os.path.join(ROOT, d_))
import sim, protocol  # noqa: E402


def measure_reads(path, row, n_rows, streams=(1, 2, 4, 8), reads=160):
    import mmap
    out = {}
    for P in streams:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT); lat = []
        def worker(seed):
            rng = np.random.default_rng(seed); buf = mmap.mmap(-1, row)
            for _ in range(reads // P):
                off = int(rng.integers(0, n_rows)) * row
                t0 = time.perf_counter(); got = os.preadv(fd, [buf], off); lat.append(time.perf_counter() - t0)
                assert got == row
        th = [threading.Thread(target=worker, args=(s,)) for s in range(P)]
        t0 = time.perf_counter()
        for t in th: t.start()
        for t in th: t.join()
        wall = time.perf_counter() - t0; os.close(fd)
        out[P] = dict(ms_per_read=float(np.median(lat)) * 1e3, gb_per_s=len(lat) * row / wall / 1e9)
        print(f"  SSD, {P} parallel streams: {out[P]['ms_per_read']:.2f} ms per expert ({row / 1e6:.1f} MB), {out[P]['gb_per_s']:.2f} GB/s in total", flush=True)
    return out


def work(cfg): return sim.simulate2(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmoe")
    ap.add_argument("--set", default="dev-gsm8k")
    ap.add_argument("--gpu-rate", type=float, default=0.25)
    ap.add_argument("--ram-rate", type=float, default=0.5)
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--out-cap", type=int, default=48)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--revalidate", action="store_true", help="keep the real runs and the SSD measurement of the existing result file; redo the replay only")
    ap.add_argument("--ssd-from", default=None, help="reuse the SSD measurement of another model's result file")
    ap.add_argument("--sweep-limit", type=int, default=12000, help="tokens replayed per sweep configuration")
    ap.add_argument("--out", default=protocol.RESULTS)
    args = ap.parse_args()
    spec = protocol.MODELS[args.model]; short = spec["id"].split("/")[-1]
    res = dict(model=spec["id"], set=args.set, args=vars(args))
    tags = ("warm", "cold")
    z = np.load(os.path.join(ROOT, "traces", f"{short}__{args.set}.npz")); meta = json.loads(str(z["meta"])); seqs = meta["seqs"]
    L, E, k = meta["num_moe_layers"], meta["num_experts"], meta["topk"]
    row = meta["expert_bytes"]
    cap, capr = int(round(args.gpu_rate * L * E)), int(round(args.ram_rate * L * E))
    dump_p = os.path.join(ROOT, "traces", "predictions", f"{short}__{args.set}__warm.npz")
    D = np.load(dump_p); dh = D["horizons"].tolist()
    far = [d for d in dh if d >= 8 and d < L]
    CFG = [("cache only", None, [], []), ("gate d=1", "gate", [1], []), ("tables d=1", "tables", [1], []), ("tables d=1, RAM d=8", "tables", [1], [8]),
           (f"tables d=1, RAM d=8,{far[-1]}", "tables", [1], [8, far[-1]]), ("perfect d=1", "perfect", [1], []), ("perfect d=1, RAM d=8", "perfect", [1], [8])]
    old_p = os.path.join(args.out, f"ssd_{short}__{args.set}.json")
    if args.revalidate:
        old = json.load(open(old_p)); res["ssd"] = old["ssd"]; res["real"] = old["real"]; res["args"] = dict(old["args"], revalidate=True)
    elif not args.no_real:
        import torch, models, offload
        from rt_predictors import DumpPredictor
        from run import trace_rows
        import linkcheck
        model, tok, info = models.load(spec["id"])
        rt = offload.Runtime(model, tok, info, n_slots=cap)
        linkcheck.check(where="ssd_tier")
        path = os.path.join(ROOT, "traces", "ssd", f"{short}.bin"); os.makedirs(os.path.dirname(path), exist_ok=True)
        t0 = time.time(); rt.enable_ssd(path, capr, args.streams)
        print(f"expert file {path}: {os.path.getsize(path) / 1e9:.1f} GB (ready in {time.time() - t0:.0f}s), O_DIRECT={rt.ssd['direct']}", flush=True)
        res["ssd"] = measure_reads(path, row, L * E)
        rows = trace_rows(z); tk = z["topk"].astype(np.int64)
        order = list(range(len(seqs)))[:args.limit]; warm = len(seqs) - 1
        prompts = {i: torch.tensor([protocol.build(tok, seqs[i], spec["chat"])[0]]) for i in order + [warm]}
        real = {}
        for rep in range(args.repeats):
            for name, arr, gh, rh in CFG:
                pred = None
                if arr == "perfect": pred = DumpPredictor(None, None, gh, k, rows, L, E, k, tk=tk, ram_horizons=rh)
                elif arr is not None: pred = DumpPredictor(D[arr], dh, gh, k, rows, L, E, k, ram_horizons=rh)
                rt.configure(caps=cap, nchunks=3, predictor=pred, caps_ram=capr)
                rt.ssd["read_s"] = 0.0; rt.ssd["reads"] = 0
                per = []
                for j, i in enumerate([warm] + order):
                    g = rt.generate(prompts[i], min(seqs[i]["n_decode"] + 1, args.out_cap), seq_index=i, expect=seqs[i]["generated"])
                    if j: per.append(g)
                nd = sum(g["n_decode"] for g in per); ds = sum(g["decode_s"] for g in per)
                real.setdefault(name, []).append(dict(tpot_ms=ds / nd * 1e3, stall_ms=sum(g["stall_decode"] for g in per) / nd * 1e3, mismatch=sum(g["mismatches"] for g in per),
                                                      ssd_ms_per_read=rt.ssd["read_s"] / max(rt.ssd["reads"], 1) * 1e3, ssd_reads=rt.ssd["reads"], link_gb_s=rt.copy_bytes / max(rt.copy_s, 1e-9) / 1e9))
                print(f"  rep {rep} {name:28s} TPOT {real[name][-1]['tpot_ms']:7.2f} ms  stalled {real[name][-1]['stall_ms']:7.2f} ms  SSD {real[name][-1]['ssd_ms_per_read']:.2f} ms/read x {rt.ssd['reads']}  "
                      f"trace-mismatch={real[name][-1]['mismatch']}", flush=True)
        res["real"] = real
        rt.close(); del rt, model
    else:
        src = args.ssd_from or os.path.join(args.out, "ssd_OLMoE-1B-7B-0924__dev-gsm8k.json")
        res["ssd"] = {int(P): v for P, v in json.load(open(src))["ssd"].items()}; res["ssd_note"] = f"SSD read rate taken from {os.path.basename(src)}, scaled by expert size"
        ref_mb = json.load(open(src))["expert_mb"]
        for v in res["ssd"].values(): v["ms_per_read"] *= (row / 1e6) / ref_mb
    res["expert_mb"] = row / 1e6
    ssd = {int(P): v for P, v in res["ssd"].items()}
    # ---- replay of the real configurations
    if "real" in res:
        sim.load_unit(short, args.set, tags=tags, limit_seqs=args.limit, warm_last=True, out_cap=args.out_cap)
        link = float(np.mean([r["link_gb_s"] for v in res["real"].values() for r in v]))
        ts = float(np.mean([r["ssd_ms_per_read"] for v in res["real"].values() for r in v if r["ssd_reads"] > 50]))
        base = dict(sim.base_cfg(link_gb_s=link), nchunks=3, caps=cap, caps_ram=capr, ssd_ms=ts, ssd_table={P: v["ms_per_read"] for P, v in ssd.items()}, ssd_streams=args.streams)
        comp = []
        for name, arr, gh, rh in CFG:
            s = sim.simulate2(dict(base, pred="none" if arr is None else ("perfect" if arr == "perfect" else f"warm/{arr}"), horizons=gh, ram_horizons=rh))
            r = float(np.mean([x["tpot_ms"] for x in res["real"][name]]))
            comp.append(dict(name=name, real_ms=r, replay_ms=s["ms_per_token"], ratio=r / s["ms_per_token"]))
            print(f"  {name:28s} real {r:7.2f} ms/token   replay {s['ms_per_token']:7.2f}   ratio {r / s['ms_per_token']:.3f}")
        res["validation"] = dict(link_gb_s=link, ssd_ms_real_mean=ts, ssd_model="reads in flight share the drive (measured 1/2/4/8-stream table)", rows=comp, note="replay prefill only warms the caches; the first sequence (warm-up) is included in the replay's mean")
    # ---- sweep
    sim.load_unit(short, args.set, tags=tags)
    base = dict(sim.base_cfg(), nchunks=3, limit=args.sweep_limit, ssd_table={P: v["ms_per_read"] for P, v in ssd.items()})
    jobs = []
    for cr in (0.125, 0.25, 0.5, 0.75, 1.0):
        for P in (1, 4, 8):
            if P not in ssd: continue
            for pred in ("none", "warm/gate", "warm/tables", "perfect"):
                for rh in ([[]] if pred == "none" else [[], [4], [8], [12], [16], [8, 16], [4, 8, 16]]):
                    rh = [d for d in rh if d < L]
                    jobs.append(dict(base, caps=cap, caps_ram=int(round(cr * L * E)), ram_rate=cr, ssd_ms=ssd[P]["ms_per_read"], ssd_streams=P, pred=pred,
                                     horizons=[] if pred == "none" else [1], ram_horizons=rh, rh=",".join(map(str, rh)) or "-"))
    seen = set(); jobs = [j for j in jobs if (key := (j["ram_rate"], j["ssd_streams"], j["pred"], j["rh"])) not in seen and not seen.add(key)]
    t0 = time.time()
    with get_context("fork").Pool(28) as pool: R = pool.map(work, jobs, chunksize=1)
    print(f"replayed {len(R)} two-tier configurations in {time.time() - t0:.0f}s (GPU cache {args.gpu_rate:.0%})")
    res["sweep"] = R
    for P in sorted({r["ssd_streams"] for r in R}):
        print(f"\nms per token, {P} SSD streams ({ssd[P]['ms_per_read']:.1f} ms per read): best RAM-horizon set per predictor")
        print(f"{'predictor':14s} " + " ".join(f"{'RAM ' + format(c, '.0%'):>20s}" for c in (0.125, 0.25, 0.5, 0.75, 1.0)))
        for pred in ("none", "warm/gate", "warm/tables", "perfect"):
            cells = []
            for c in (0.125, 0.25, 0.5, 0.75, 1.0):
                rs = [r for r in R if r["ssd_streams"] == P and r["pred"] == pred and r["ram_rate"] == c]
                b = min(rs, key=lambda r: r["ms_per_token"]); n0 = next(r for r in rs if r["rh"] == "-")
                cells.append(f"{b['ms_per_token']:7.1f} ({b['rh']:>6s}) {n0['ms_per_token']:5.0f}")
            print(f"{pred:14s} " + " ".join(cells) + "   [best (RAM horizons) / no RAM horizon]")
    json.dump(res, open(os.path.join(args.out, f"ssd_{short}__{args.set}.json"), "w"), indent=1, default=float)
    print(f"saved {args.out}/ssd_{short}__{args.set}.json")


if __name__ == "__main__":
    main()
