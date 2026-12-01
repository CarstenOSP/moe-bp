"""Measure the transfer constants used by analysis/replay.py (plan.md step 1, transfer part only).

RAM->GPU: copies expert-sized blocks from pinned host memory to the GPU, one at a time and in batches.
SSD->RAM (--ssd-file PATH): writes a test file at PATH, then reads expert-sized blocks from random offsets
with O_DIRECT, so the page cache is bypassed. Both fit
    time = overhead + bytes / bandwidth.
Per-layer compute is NOT measured here; replay.py splits the measured per-token compute evenly over layers.
"""
import argparse, json, mmap, os, time
import numpy as np
import torch


def measure_ssd(path, expert_mb, reps, file_gb=4):
    blk = 1 << 20
    chunk = np.random.default_rng(0).integers(0, 256, 64 * blk, dtype=np.uint8).tobytes()
    with open(path, "wb") as f:
        for _ in range(file_gb * 1024 // 64):
            f.write(chunk)
        f.flush(); os.fsync(f.fileno())
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    rng = np.random.default_rng(1); xs, ys, rows = [], [], []
    try:
        for mb in expert_mb:
            for batch in [1, 2, 4]:
                n = (int(mb * 1e6 * batch) // 4096 + 1) * 4096
                buf = mmap.mmap(-1, n)                      # page-aligned, as O_DIRECT requires
                ts = []
                for _ in range(max(reps // batch, 20)):
                    off = int(rng.integers(0, (size - n) // 4096)) * 4096
                    t0 = time.perf_counter(); got = os.preadv(fd, [buf], off); ts.append(time.perf_counter() - t0)
                    assert got == n
                med = float(np.median(ts)) * 1e3
                rows.append(dict(expert_mb=mb, batch=batch, ms=med, ms_per_expert=med / batch, gb_per_s=mb * batch / med))
                xs.append(mb * batch); ys.append(med)
                print(f"SSD read {mb:5.1f} MB x {batch}: {med:7.3f} ms  ({med / batch:.3f} ms/expert, {mb * batch / med:.2f} GB/s)")
                buf.close()
    finally:
        os.close(fd); os.remove(path)
    slope, icpt = np.polyfit(xs, ys, 1)
    print(f"SSD fit: time = {icpt:.3f} ms + MB / {1.0 / slope:.2f} GB/s")
    return dict(fit=dict(overhead_ms=float(icpt), gb_per_s=float(1.0 / slope)), rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--expert-mb", nargs="+", type=float, default=[12.6, 17.3], help="OLMoE and DeepSeek-V2-Lite expert sizes at 16 bits")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out", default="results/timing_transfer.json")
    ap.add_argument("--ssd-file", default=None, help="path on the SSD to test (a 4 GB file is written there and removed); adds ssd_fit to the output")
    ap.add_argument("--skip-gpu", action="store_true", help="only run the SSD measurement and merge it into the existing output file")
    args = ap.parse_args()
    if args.skip_gpu:
        out = json.load(open(args.out))
        ssd = measure_ssd(args.ssd_file, args.expert_mb, args.reps)
        out.update(ssd_fit=ssd["fit"], ssd_rows=ssd["rows"])
        json.dump(out, open(args.out, "w"), indent=1); print(f"saved {args.out}"); return
    dev = torch.device(args.device)
    xs, ys, rows = [], [], []
    for mb in args.expert_mb:
        for batch in [1, 2, 4, 8, 16]:
            n = int(mb * 1e6 / 2) * batch
            src = torch.empty(n, dtype=torch.float16).pin_memory(); src.normal_()
            dst = torch.empty(n, dtype=torch.float16, device=dev)
            for _ in range(5):
                dst.copy_(src, non_blocking=True)
            torch.cuda.synchronize(dev)
            ts = []
            for _ in range(args.reps // batch + 5):
                t0 = time.perf_counter(); dst.copy_(src, non_blocking=True); torch.cuda.synchronize(dev); ts.append(time.perf_counter() - t0)
            med = float(np.median(ts)) * 1e3
            rows.append(dict(expert_mb=mb, batch=batch, ms=med, ms_per_expert=med / batch, gb_per_s=mb * batch / med))
            xs.append(mb * batch); ys.append(med)
            print(f"expert {mb:5.1f} MB x {batch:2d}: {med:7.3f} ms  ({med / batch:.3f} ms/expert, {mb * batch / med:.1f} GB/s)")
            del src, dst
    slope, icpt = np.polyfit(xs, ys, 1)
    fit = dict(overhead_ms=float(icpt), gb_per_s=float(1.0 / slope), gpu=torch.cuda.get_device_name(dev))
    print(f"fit: time = {icpt:.3f} ms + MB / {1.0 / slope:.1f} GB/s")
    out = dict(fit=fit, rows=rows)
    if args.ssd_file:
        ssd = measure_ssd(args.ssd_file, args.expert_mb, args.reps)
        out.update(ssd_fit=ssd["fit"], ssd_rows=ssd["rows"])
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
