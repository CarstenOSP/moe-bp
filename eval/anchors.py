"""Calibration anchors (plan.md section 4, rule 3; WP-E "done when"): do our runtime and replay land on the two
timing numbers the papers state in their text?

ProMoE (motivation): deepseek-moe-16b-chat, transformers, FP16, half of the experts offloaded: TPOT 67.9 ms of
which 58.1 ms is fetching experts. Their link: 23.9 GB/s measured.
HOBBIT (Sec. 2.1): loading one Mixtral-8x7B layer's experts over PCIe 4.0 (32 GB/s) takes about 80 ms, computing
the layer on an RTX 4090 about 3 ms.

  python eval/anchors.py -> <results>/anchors.json
"""
import json, os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("analysis", "eval"): sys.path.insert(0, os.path.join(ROOT, d_))
import sim, protocol  # noqa: E402

R = protocol.RESULTS; out = {}
short = protocol.MODELS["ds-moe-16b"]["id"].split("/")[-1]
if os.path.exists(os.path.join(R, f"profile_{short}.json")):
    G = sim.load_unit(short, "promoe", tags=())
    L, E, k = G["L"], G["E"], G["k"]
    rng = np.random.default_rng(0)
    half_random = [int(T * E + e) for T in range(L) for e in rng.permutation(E)[:E // 2]]
    t_ = np.load(os.path.join(ROOT, "traces", f"{short}__train.npz"))["topk"]
    freq = np.stack([np.bincount(t_[:, T].ravel(), minlength=E) for T in range(L)])
    half_popular = [int(T * E + e) for T in range(L) for e in np.argsort(-freq[T], kind="stable")[:E // 2]]
    rows = []
    for link, lab in ((23.9, "ProMoE's link (23.9 GB/s)"), (None, "this machine's link")):
        base = dict(sim.base_cfg(link_gb_s=link), nchunks=1, reorder=False, clear_stale=False, pred="none", horizons=[], policy="lru", prefill=None)
        for name, kw in (("static: a random half resident, the rest loaded on demand", dict(caps=k, fixed=half_random)),
                         ("static: the most-used half resident", dict(caps=k, fixed=half_popular)),
                         ("per-layer LRU holding half", dict(caps=[E // 2] * L))):
            r = sim.simulate(dict(base, **kw))
            rows.append(dict(link=lab, gb_per_s=base["gb_per_s"], config=name, tpot_ms=r["ms_per_token"], loading_ms=r["stall_ms_per_token"], compute_ms=r["ms_per_token"] - r["stall_ms_per_token"],
                             misses_per_token=r["transfers_per_token"], loading_vs_published=r["stall_ms_per_token"] / 58.1))
            print(f"{lab:28s} {name:58s} TPOT {r['ms_per_token']:6.1f} ms, loading {r['stall_ms_per_token']:6.1f} ms ({r['stall_ms_per_token'] / 58.1:.2f}x of ProMoE's 58.1), "
                  f"compute {rows[-1]['compute_ms']:.1f} ms (ProMoE: 9.8), {r['transfers_per_token']:.1f} loads per token")
    out["promoe"] = dict(published=dict(tpot_ms=67.9, loading_ms=58.1, compute_ms=9.8), rows=rows, needed_per_token=L * k, expert_mb=G["expert_mb"])
short = protocol.MODELS["mixtral"]["id"].split("/")[-1]
p = os.path.join(R, f"profile_{short}.json")
if os.path.exists(p):
    pr = json.load(open(p)); L, E, k = pr["L"], pr["E"], pr["k"]
    layer_mb = pr["expert_mb"] * E; ours = pr["profiled"]["link_gb_s"]
    comp = float(np.mean(pr["pre"][1:])) + pr["ex1"] * k
    out["hobbit"] = dict(published=dict(load_layer_ms=80, compute_layer_ms=3, link_gb_s=32), layer_mb=layer_mb, load_layer_ms_at_32=layer_mb / 32, load_layer_ms_here=layer_mb / ours,
                         link_gb_s_here=ours, compute_layer_ms_here=comp, load_k_experts_ms_here=pr["expert_mb"] * k / ours)
    print(f"HOBBIT: one Mixtral layer = {layer_mb / 1e3:.2f} GB of experts: {layer_mb / 32:.0f} ms at 32 GB/s (published: about 80), {layer_mb / ours:.0f} ms at this machine's {ours:.1f} GB/s; "
          f"computing a layer here: {comp:.2f} ms (published: about 3); the {k} experts a token needs: {pr['expert_mb'] * k / ours:.0f} ms")
json.dump(out, open(os.path.join(R, "anchors.json"), "w"), indent=1, default=float)
