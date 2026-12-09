"""Measure the compute constants the replay needs (plan.md WP-E / old step 1), in the real runtime.

Per decode token and MoE layer T:
  pre[T]   ms from the end of the previous layer's experts to the moment layer T's routing is known on the host
           (attention, norms, router; for T = 0 also the LM head, argmax and embedding between tokens)
  ex1      ms per routed expert (gate/up/down products), stalls excluded
Prefill of n tokens:  pre_pf[T] = a[T] + b[T] * n,  and per expert c0 + c1 * (tokens routed to it).
Checks: (1) the per-layer times of a profiled run sum to its per-token time; (2) an unprofiled run's per-token
time minus its measured stall equals that sum within a few percent (the profiler adds one GPU sync per layer).
Overlap: the same prompts are run with the link kept busy by prefetches (perfect predictions, d = 1 and 4);
compute per token and link rate are compared with the idle-link values.

  python runtime/profile_compute.py --model olmoe        -> <results>/profile_<model>.json
"""
import argparse, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("runtime", "eval", "analysis", "predictors"): sys.path.insert(0, os.path.join(ROOT, d_))
import models, offload, protocol, linkcheck  # noqa: E402
from rt_predictors import DumpPredictor  # noqa: E402
from run import trace_rows, env_info  # noqa: E402


def layer_times(prof, L):
    """prof rows (step, li, t_a, t_b, stall, N, U) -> per step: pre [L], ex [L] (stall removed), N, U [L]."""
    by = {}
    for r in prof: by.setdefault(r[0], []).append(r)
    steps = sorted(by); out = []
    for s in steps:
        rows = sorted(by[s], key=lambda r: r[1])
        if len(rows) != L: continue
        prev_end = by[s - 1][-1][3] if (s - 1) in by and len(by[s - 1]) == L else None
        pre = [(rows[0][2] - prev_end) if prev_end is not None else np.nan] + [rows[i][2] - rows[i - 1][3] for i in range(1, L)]
        ex = [r[3] - r[2] - r[4] for r in rows]
        out.append(dict(step=s, pre=np.array(pre) * 1e3, ex=np.array(ex) * 1e3, N=rows[0][5], U=np.array([r[6] for r in rows])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmoe")
    ap.add_argument("--set", default=None, help="prompt set with a trace (default: dev-gsm8k for dev models, hobbit for core models)")
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=protocol.RESULTS)
    args = ap.parse_args()
    spec = protocol.MODELS[args.model]; short = spec["id"].split("/")[-1]
    set_name = args.set or ("dev-gsm8k" if spec["role"] == "dev" else "hobbit")
    z = np.load(os.path.join(ROOT, "traces", f"{short}__{set_name}.npz")); meta = json.loads(str(z["meta"])); seqs = meta["seqs"]
    model, tok, info = models.load(spec["id"], args.device)
    rt = offload.Runtime(model, tok, info, args.device)
    linkcheck.check(where="profile_compute", dev=args.device)
    L, E, k = rt.L, rt.E, rt.k
    pick = list(range(len(seqs)))[-args.prompts:]
    ids = {i: torch.tensor([protocol.build(tok, seqs[i], spec["chat"])[0]]) for i in pick}

    def run(prof, pred=None, caps="max"):
        rt.configure(caps=caps, predictor=pred, nchunks=3)
        rt.generate(ids[pick[0]], 8, seq_index=pick[0])                       # warm-up
        rt.prof = [] if prof else None
        res = [rt.generate(ids[i], min(args.tokens, seqs[i]["n_decode"] + 1), seq_index=i) for i in pick]
        p = rt.prof; rt.prof = None
        nd = sum(r["n_decode"] for r in res)
        return dict(token_ms=sum(r["decode_s"] for r in res) / nd * 1e3, stall_ms=sum(r["stall_decode"] for r in res) / nd * 1e3,
                    link_gb_s=rt.copy_bytes / max(rt.copy_s, 1e-9) / 1e9, transfers=rt.eng.stats()["transfers"]), p

    plain, _ = run(False)
    profd, prof = run(True)
    lt = [t for t in layer_times(prof, L) if t["N"] == 1 and not np.isnan(t["pre"][0])]
    pre = np.median(np.stack([t["pre"] for t in lt]), 0); ex = np.median(np.stack([t["ex"] for t in lt]), 0)
    pre_mean = np.mean(np.stack([t["pre"] for t in lt]), 0); ex_mean = np.mean(np.stack([t["ex"] for t in lt]), 0)
    ex1 = float(np.median(ex) / k)
    compute_sum = float(pre_mean.sum() + ex_mean.sum())
    # ---- overlap: link busy during compute
    rows = trace_rows(z); tk = z["topk"].astype(np.int64)
    busy, prof_b = run(True, DumpPredictor(None, None, [1, min(4, L - 1)], k, rows, L, E, k, tk=tk), caps=max(4 * k, rt.max_slots // 8))
    lb = [t for t in layer_times(prof_b, L) if t["N"] == 1 and not np.isnan(t["pre"][0])]
    busy_sum = float(np.mean(np.stack([t["pre"] for t in lb]), 0).sum() + np.mean(np.stack([t["ex"] for t in lb]), 0).sum())
    # ---- prefill: exact content lengths
    rt.configure(caps="max", nchunks=3)
    samples = []
    for n in (16, 32, 64, 128, 256, 512):
        for j in range(3):
            rec = dict(dataset="gsm8k", index=300 + j, mode="exact", length=n, out=1, eos=False)
            x = torch.tensor([protocol.build(tok, rec, spec["chat"])[0]])
            rt.generate(x, 1)                                                # first pass loads the experts
            rt.prof = []; t0 = time.perf_counter(); g = rt.generate(x, 1); p = rt.prof; rt.prof = None
            rows_ = sorted(p, key=lambda r: r[1])
            samples.append(dict(n=int(x.shape[1]), ttft_ms=g["ttft"] * 1e3, stall_ms=g["stall_prefill"] * 1e3,
                                first=(rows_[0][2] - t0) * 1e3, pre=[(rows_[i][2] - rows_[i - 1][3]) * 1e3 for i in range(1, L)],
                                ex=[(r[3] - r[2] - r[4]) * 1e3 for r in rows_], U=[r[6] for r in rows_], tail=(t0 + g["ttft"] - rows_[-1][3]) * 1e3))
    ns = np.array([s["n"] for s in samples], dtype=float)
    A = np.stack([np.ones_like(ns), ns], 1)
    a = np.zeros(L); b = np.zeros(L)
    first = np.array([s["first"] + s["tail"] for s in samples])               # layer 0's "pre" carries everything outside the MoE layers
    a[0], b[0] = np.linalg.lstsq(A, first, rcond=None)[0]
    for T in range(1, L):
        a[T], b[T] = np.linalg.lstsq(A, np.array([s["pre"][T - 1] for s in samples]), rcond=None)[0]
    X = np.array([[u, s["n"] * k] for s in samples for u in s["U"]], dtype=float); y = np.array([e for s in samples for e in s["ex"]])
    c0, c1 = np.linalg.lstsq(X, y, rcond=None)[0]
    pred_ttft = np.array([(a + b * s["n"]).sum() + c0 * sum(s["U"]) + c1 * s["n"] * k * L for s in samples])
    meas = np.array([s["ttft_ms"] - s["stall_ms"] for s in samples])
    out = dict(model=spec["id"], set=set_name, env=env_info(), L=L, E=E, k=k, expert_mb=rt.expert_bytes / 1e6, non_expert_gb=rt.non_expert_gb, max_slots=rt.max_slots,
               pre=pre_mean.tolist(), pre_median=pre.tolist(), ex_layer=ex_mean.tolist(), ex1=float(ex_mean.mean() / k), ex1_median=ex1,
               compute_ms_per_token=compute_sum, profiled=profd, unprofiled=plain,
               check_sum_vs_unprofiled=compute_sum / max(plain["token_ms"] - plain["stall_ms"], 1e-9),
               overlap=dict(compute_ms_busy=busy_sum, compute_ratio=busy_sum / compute_sum, link_gb_s_busy=busy["link_gb_s"], link_gb_s_idle=profd["link_gb_s"], run=busy),
               prefill=dict(a=a.tolist(), b=b.tolist(), c0=float(c0), c1=float(c1), fit_error=float(np.mean(np.abs(pred_ttft - meas) / meas)),
                            samples=[dict(n=s["n"], compute_ms=float(m_), fit_ms=float(p_)) for s, m_, p_ in zip(samples, meas, pred_ttft)]))
    os.makedirs(args.out, exist_ok=True)
    json.dump(out, open(os.path.join(args.out, f"profile_{short}.json"), "w"), indent=1, default=float)
    print(f"{short}: compute {compute_sum:.2f} ms/token = sum of per-layer times (pre {pre_mean.sum():.2f} + experts {ex_mean.sum():.2f}; {out['ex1']:.3f} ms per expert)")
    print(f"  unprofiled run: {plain['token_ms']:.2f} ms/token of which {plain['stall_ms']:.2f} ms stalled -> compute {plain['token_ms'] - plain['stall_ms']:.2f}; ratio profiled sum / unprofiled = {out['check_sum_vs_unprofiled']:.3f}")
    print(f"  link busy (perfect prefetch): compute {busy_sum:.2f} ms/token ({busy_sum / compute_sum:.3f}x), link {busy['link_gb_s']:.1f} GB/s vs {profd['link_gb_s']:.1f} GB/s idle")
    print(f"  prefill fit: mean abs error {out['prefill']['fit_error']:.1%}; " + ", ".join(f"n={s['n']}: {s['compute_ms']:.0f} ms" for s in out["prefill"]["samples"][::3]))
    rt.close()


if __name__ == "__main__":
    main()
