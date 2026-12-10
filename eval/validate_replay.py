"""Real run vs replay (plan.md WP-F acceptance): replays every configuration of a runtime/run.py result with the
same prompts, memory setting and mechanisms, using the model's measured compute profile and link rate, and
compares decode ms per token and TTFT.

  python eval/validate_replay.py <results>/run_<model>__<set>__<suite>.json

Acceptance: real ms/token within 15% of the replay for every configuration, the same ordering of
configurations, and repeats of the real run within 3% of each other.
"""
import json, os, sys
from multiprocessing import get_context
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("analysis", "eval"): sys.path.insert(0, os.path.join(ROOT, d_))
import sim, configs  # noqa: E402


def real_summary(res):
    """Per configuration: ms/token and TTFT per repeat."""
    out = {}
    for name, r in res.items():
        tp = []; tt = []; ld = []
        for rep in r["repeats"]:
            ps = rep["prompts"]; nd = sum(p["n_decode"] for p in ps)
            tp.append(sum(p["decode_s"] for p in ps) / max(nd, 1) * 1e3); tt.append(np.mean([p["ttft"] for p in ps]) * 1e3)
            ld.append(sum(p["stall_decode"] for p in ps) / max(sum(p["decode_s"] for p in ps), 1e-9))
        nd = sum(p["n_decode"] for p in r["repeats"][0]["prompts"])
        v = tp if nd else tt                                   # a prefill-only set is judged on TTFT
        out[name] = dict(tpot=float(np.mean(tp)), tpot_reps=tp, ttft_reps=tt, spread=float((max(v) - min(v)) / np.mean(v)), ttft=float(np.mean(tt)), loading=float(np.mean(ld)), n_decode=nd,
                         hit=float(np.mean([rep["engine"]["hit_rate"] for rep in r["repeats"]])))
    return out


def run(path, link=None, quiet=False):
    R = json.load(open(path)); a = R["args"]
    short = R["model"].split("/")[-1]
    tags = ("warm", "cold", "baselines")
    n_seq = len(next(iter(R["results"].values()))["repeats"][0]["prompts"])
    order = [p["seq"] for p in next(iter(R["results"].values()))["repeats"][0]["prompts"]]
    sim.load_unit(short, R["set"], tags=tags, order=order, warm_last=True, out_cap=a["out_cap"])
    L, E, k = R["L"], R["E"], R["k"]
    freq = None
    tp = os.path.join(ROOT, "traces", f"{short}__train.npz")
    if os.path.exists(tp):
        t_ = np.load(tp)["topk"]; freq = np.stack([np.bincount(t_[:, T].ravel(), minlength=E) for T in range(L)]).astype(float)
    cfgs = [c for c in configs.suite(R["suite"], L, E, k, R["slots"], freq, far=a.get("far", 8)) if c["name"] in R["results"]]
    real = real_summary(R["results"])
    link = link or float(np.mean([rep["link_gb_s"] for r in R["results"].values() for rep in r["repeats"] if rep["link_gb_s"] > 1]))
    base = dict(sim.base_cfg(link_gb_s=link), skip_seqs=1)
    jobs = [sim.from_run_config(c, base) for c in cfgs]
    with get_context("fork").Pool(min(16, len(jobs))) as pool:
        S = pool.map(sim.simulate, jobs, chunksize=1)
    rows = []
    for c, s in zip(cfgs, S):
        r = real[c["name"]]
        rows.append(dict(name=c["name"], real_tpot=r["tpot"], sim_tpot=s["ms_per_token"], ratio=r["tpot"] / max(s["ms_per_token"], 1e-9), real_ttft=r["ttft"], sim_ttft=s["ttft_ms"],
                         ttft_ratio=r["ttft"] / max(s["ttft_ms"], 1e-9), spread=r["spread"], real_loading=r["loading"], sim_loading=s["loading_share"], real_hit=r["hit"], sim_hit=s["hit_rate"]))
    prefill_only = all(real[c["name"]]["n_decode"] == 0 for c in cfgs)
    # generated tokens that differ from the trace the replay uses (0 when the trace was collected on the machine of the run)
    first = next(iter(R["results"].values()))["repeats"][0]["prompts"]
    mism = int(sum(p.get("mismatch", 0) for p in first)); n_tok = int(sum(p["n_decode"] for p in first))
    kx, ky, what = ("real_ttft", "sim_ttft", "TTFT") if prefill_only else ("real_tpot", "sim_tpot", "TPOT")
    x = np.array([r[kx] for r in rows]); y = np.array([r[ky] for r in rows])
    rank = lambda v: np.argsort(np.argsort(v))
    rho = float(np.corrcoef(rank(x), rank(y))[0, 1]) if len(rows) > 2 else float("nan")
    out = dict(run=os.path.basename(path), link_gb_s=link, metric=what, rows=rows, spearman=rho, max_abs_dev=float(np.max(np.abs(x / y - 1))), mean_abs_dev=float(np.mean(np.abs(x / y - 1))),
               within_15=bool(np.all(np.abs(x / y - 1) <= 0.15)), max_spread=float(max(r["spread"] for r in rows)), trace_mismatch=mism, n_decode=n_tok)
    if not quiet:
        print(f"{os.path.basename(path)}: link {link:.1f} GB/s, compute {sum(base['pre']) + base['ex1'] * k * L:.2f} ms/token")
        print(f"{'configuration':24s} {'real TPOT':>9s} {'replay':>8s} {'ratio':>6s} | {'real TTFT':>9s} {'replay':>8s} {'ratio':>6s} | {'repeat spread':>13s} | loading real/replay | hit real/replay")
        for r in rows:
            print(f"{r['name']:24s} {r['real_tpot']:9.2f} {r['sim_tpot']:8.2f} {r['ratio']:6.3f} | {r['real_ttft']:9.1f} {r['sim_ttft']:8.1f} {r['ttft_ratio']:6.3f} | {r['spread']:13.1%} | "
                  f"{r['real_loading']:8.1%} {r['sim_loading']:8.1%} | {r['real_hit']:.3f} {r['sim_hit']:.3f}")
        print(f"{what}: max |real/replay - 1| = {out['max_abs_dev']:.1%}, mean {out['mean_abs_dev']:.1%}; within 15%: {out['within_15']}; rank correlation {rho:.3f}; largest repeat spread {out['max_spread']:.1%}")
        if out["max_spread"] > 0.03: print("Repeats of the real run differ by more than 3%: the machine was not idle (or the link rate changed) and this comparison is not valid.")
        if mism: print(f"{mism} of {n_tok} generated tokens differ from the trace (collected on other hardware?): the replay follows the trace, the run did not. "
                       f"Recollect this set on this machine (eval/make_jobs.py <model> collect dumps) if the deviation above matters.")
    json.dump(out, open(path.replace("run_", "validate_"), "w"), indent=1)
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]: run(p)
