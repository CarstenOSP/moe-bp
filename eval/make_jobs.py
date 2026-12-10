"""Print the job list for one model (plan.md order of work): collect -> dumps -> baselines -> profile -> output
check -> inline check -> real runs -> replay. Append the output to traces/jobs.txt; collect/queue.sh runs it line
by line, one job at a time (timed runs need the GPU and the CPU to themselves).

  python eval/make_jobs.py setup >> traces/jobs.txt           # once per machine: link rate, copy / compute overlap
  python eval/make_jobs.py ds-moe-16b >> traces/jobs.txt      # everything for one model (names: eval/protocol.py)
  python eval/make_jobs.py olmoe run replay                   # only some stages
  python eval/make_jobs.py olmoe moe-infinity ssd             # the optional stages (not in the default list)
  python eval/make_jobs.py olmoe calibrate replay             # replay for this machine without the timed suites (below)
  python eval/make_jobs.py report >> traces/jobs.txt          # tables and figures from everything in <results>

Logs and results go to <results> = $MOE_BP_RESULTS (default results/run). MoE-Infinity runs in its own
environment: set MOE_INFINITY_PYTHON to that environment's interpreter.
The runs use all free memory of the GPU (the "b24" in file names is the 24 GB card the protocol assumes). On a
larger GPU, MOE_BP_BUDGET_GB=24 keeps that budget: non-expert weights + 1.5 GB reserve + expert slots <= 24 GB.

Replay only (stage `calibrate`, then `replay`): the replay takes everything it knows about the hardware from
the model's compute profile (compute per layer, link rate, both also while the other is busy), so a machine needs
only that profile, not the timed suites. `calibrate` measures the profile and then checks the one thing the
profile does not measure, how the replay combines the two into stalls: a short real run (3 prompts, 4
configurations, 25% cache so that experts are loaded on any GPU) is compared with its replay by
eval/validate_replay.py. Traces and prediction dumps (traces/*.npz, traces/predictions/) may be copied from
another machine for this; validate_replay.py reports how many generated tokens differ from the copied trace.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol

LOG = os.path.relpath(protocol.RESULTS, protocol.ROOT)


def jobs(m, stages):
    spec = protocol.MODELS[m]; core = spec["role"] == "core"
    sets = [s for s in (["train"] + protocol.TEST_SETS if core else protocol.DEV_SETS) if protocol.records(s, m)]
    tests = [s for s in sets if s != "train"]
    out = []
    if "collect" in stages:
        for s in sets:
            # --prefetch 1 only makes collection faster on models that do not fit on the GPU; the trace does not depend on it
            out.append(f"python collect/collect_traces.py --model {m} --set {s} {'--save-hidden ' if core else ''}--prefetch 1 > {LOG}/collect_{m}__{s}.log 2>&1")
    if "dumps" in stages:
        for s in tests:
            if core:
                out.append(f"python predictors/fast.py --model {m} --warm train --score {s} --dump > {LOG}/fast_{m}__{s}_warm.log 2>&1")
                out.append(f"python predictors/fast.py --model {m} --score {s} --dump > {LOG}/fast_{m}__{s}_cold.log 2>&1")
            else:
                others = " ".join(x for x in tests if x != s)
                out.append(f"python predictors/fast.py --model {m} --warm {others} --score {s} --dump > {LOG}/fast_{m}__{s}_warm.log 2>&1")
                out.append(f"python predictors/fast.py --model {m} --score {s} --dump > {LOG}/fast_{m}__{s}_cold.log 2>&1")
        if core: out.append(f"python baselines/build.py --model {m} --device cuda:0 --sets {' '.join(tests)} > {LOG}/baselines_{m}.log 2>&1")
        else: out.append(f"python predictors/fast.py --model {m} --score {' '.join(sorted(tests))} --name dev --dump > {LOG}/fast_{m}__dev.log 2>&1")
    PROFILE = f"python runtime/profile_compute.py --model {m} > {LOG}/profile_{m}.log 2>&1"
    if "profile" in stages:
        out.append(PROFILE)
        out.append(f"python runtime/selfcheck.py --model {m} > {LOG}/selfcheck_{m}.log 2>&1")
        chk = ("hobbit", 6 if m == "mixtral" else 20) if core else ("dev-gsm8k", 60)
        out.append(f"python eval/inline_check.py --model {m} --set {chk[0]} --limit {chk[1]} > {LOG}/inline_check_{m}.log 2>&1")
    gb = os.environ.get("MOE_BP_BUDGET_GB")                             # GPU budget; unset = all free memory of the GPU the job runs on
    run = lambda s, suite, extra="", tag="": (f"python runtime/run.py --model {m} --set {s} --suite {suite} {extra}{f' --gb {gb}' if gb and suite != 'e4' else ''} --tag {tag or 'b24'} > {LOG}/run_{m}__{s}__{suite}_{tag or 'b24'}.log 2>&1; "
                                             f"python eval/validate_replay.py {LOG}/run_{protocol.MODELS[m]['id'].split('/')[-1]}__{s}__{suite}_{tag or 'b24'}.json >> {LOG}/validate_{m}.log 2>&1")
    slow = m == "mixtral"
    n_of = lambda s: len(protocol.records(s, m))
    sel = lambda s, n: f"--stride {max(1, n_of(s) // n)} --limit {n}"          # n prompts spread over the set
    cap = "--out-cap 24" if slow else "--out-cap 48"
    # the main set gets every configuration; the other sets and the memory sweep a reduced list (one GPU, see protocol.md)
    CORE = "on-demand lru-layer lru static eap moe-inf fate hobbit promoe ours-near ours perfect perfect-far"
    MEM = "lru-layer lru static fate hobbit promoe ours-near ours perfect-far promoe-paper ours-layer"
    PRE = "lru-layer lru static fate hobbit promoe ours perfect fate-paper promoe-paper ours-layer"
    if "run" in stages:
        main_set = tests[0] if not core else ("hobbit" if m == "mixtral" else "promoe")
        out.append(run(main_set, "e2", f"{sel(main_set, 4 if slow else 10)} {cap} --repeats 3" + (f" --only {CORE}" if slow else "")))
        for s in ([s for s in tests if s not in ("fate-prefill", main_set)] if core else []):
            out.append(run(s, "e2", f"{sel(s, 4 if slow else 6)} {cap} --repeats {2 if slow else 3} --only {CORE}"))
        if "fate-prefill" in tests: out.append(run("fate-prefill", "e3", f"{sel('fate-prefill', 18)} --repeats 3 --only {PRE}"))
        elif core: out.append(run("hobbit", "e3", f"{sel('hobbit', 6)} --out-cap 1 --repeats 3 --only {PRE}", "prefill"))
        for r in ((0.125, 0.25, 0.5) if not slow else (0.125,)):
            out.append(run(main_set, "e4", f"{sel(main_set, 4 if slow else 6)} {cap} --repeats 2 --rate {r} --only {MEM}", f"r{int(r * 1000):03d}"))
        out.append(run(main_set, "e6", f"{sel(main_set, 4 if slow else 6)} {cap} --repeats {2 if slow else 3}"))
        if not slow: out.append(run(main_set, "e8", f"{sel(main_set, 6)} {cap} --repeats 3"))
    if "calibrate" in stages:                                           # replay only: the profile, and a short real run against its replay
        s = "dev-gsm8k" if not core else ("hobbit" if slow else "promoe")
        if "profile" not in stages: out.append(PROFILE)
        if "run" not in stages: out.append(run(s, "e2", f"{sel(s, 3)} {cap} --repeats 2 --rate 0.25 --only on-demand lru-layer lru ours", "spot"))
    if "replay" in stages:
        for s in tests: out.append(f"python eval/replay_matrix.py --model {m} --set {s} > {LOG}/replay_{m}__{s}.log 2>&1")
    if "moe-infinity" in stages:                                        # as shipped; ratios = share of GPU memory it may use
        s = "promoe" if core and m != "mixtral" else ("hobbit" if core else "dev-wikitext")
        for r in (0.75, 0.50, 0.25):
            out.append(f"${{MOE_INFINITY_PYTHON:-python}} eval/run_moe_infinity.py --model {m} --set {s} {sel(s, 4 if slow else 10)} --tokens {24 if slow else 48} "
                       f"--device-memory-ratio {r:.2f} --tag r{int(r * 100)} > {LOG}/moe_infinity_{m}_r{int(r * 100)}.log 2>&1")
    if "ssd" in stages:                                                 # SSD tier: writes every expert to traces/ssd/<model>.bin
        out.append(f"python eval/ssd_tier.py --model {m} --set {'promoe' if core else 'dev-gsm8k'} > {LOG}/ssd_{m}.log 2>&1")
    return out


SETUP = [f"python analysis/measure_timing.py --out {LOG}/timing_transfer.json > {LOG}/timing_transfer.log 2>&1",
         f"python eval/overlap_test.py olmoe > {LOG}/overlap_test_olmoe.log 2>&1"]
REPORT = [f"python eval/e1_table.py > {LOG}/e1.log 2>&1; python eval/anchors.py > {LOG}/anchors.log 2>&1; python eval/report.py > {LOG}/report.log 2>&1"]


if __name__ == "__main__":
    if sys.argv[1] in ("setup", "report"): print("\n".join(SETUP if sys.argv[1] == "setup" else REPORT))
    else: print("\n".join(jobs(sys.argv[1], sys.argv[2:] or ["collect", "dumps", "profile", "run", "replay"])))
