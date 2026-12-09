"""Host RAM -> GPU copy rate, checked around timed runs.

Every timing in this study scales with the rate at which expert weights reach the GPU, so a run that saw a
different rate than the one the replay assumes is not comparable. check() measures the rate (or takes the rate a
run observed), compares it with the reference in <results>/timing_transfer.json (analysis/measure_timing.py) and
prints a warning when it is lower. It never stops a run; the measured rate is stored with every result.

  python runtime/linkcheck.py        prints the PCIe state and the measured rate
"""
import json, os, subprocess, sys, time
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "eval"))
import protocol  # noqa: E402


def pcie(dev="cuda:0"):
    """Negotiated and maximum PCIe link of the GPU from sysfs (Linux); empty strings where that is not available."""
    q = lambda a: subprocess.run(a, shell=True, capture_output=True, text=True).stdout.strip()
    i = torch.device(dev).index or 0
    bus = q(f"nvidia-smi -i {i} --query-gpu=pci.bus_id --format=csv,noheader").lower().replace("00000000", "0000")
    rd = lambda f: q(f"cat /sys/bus/pci/devices/{bus}/{f} 2>/dev/null") if bus else ""
    return dict(speed=rd("current_link_speed"), width=rd("current_link_width"), max_speed=rd("max_link_speed"), max_width=rd("max_link_width"))


def reference():
    """The rate measured by analysis/measure_timing.py, GB/s; None if that has not been run."""
    try: return float(json.load(open(os.path.join(protocol.RESULTS, "timing_transfer.json")))["fit"]["gb_per_s"])
    except Exception: return None


def measure(dev="cuda:0", gb=1.0, n=3):
    """Pinned host memory -> GPU, best of n copies of `gb` GB."""
    x = torch.empty(int(gb * (1 << 30)), dtype=torch.uint8).pin_memory(); y = torch.empty_like(x, device=dev)
    best = 0.0
    for _ in range(n):
        torch.cuda.synchronize(dev); t = time.perf_counter(); y.copy_(x, non_blocking=True); torch.cuda.synchronize(dev)
        best = max(best, x.numel() / 1e9 / (time.perf_counter() - t))
    del x, y; torch.cuda.empty_cache()
    return best


def check(rate=None, where="", share=0.8, dev="cuda:0"):
    """rate: a link rate already observed by the caller (GB/s); None -> measure now. Returns the rate."""
    rate = measure(dev) if rate is None else rate
    ref = reference()
    if ref is not None and rate < share * ref:
        st = pcie(dev)
        print(f"WARNING {where}: host -> GPU copies run at {rate:.1f} GB/s against {ref:.1f} GB/s in timing_transfer.json "
              f"(PCIe {st['speed']} x{st['width']}, max {st['max_speed']} x{st['max_width']}). Timings of this run are not comparable.", flush=True)
    return rate


if __name__ == "__main__":
    print(pcie(), f"{measure():.1f} GB/s measured, reference {reference()}")
