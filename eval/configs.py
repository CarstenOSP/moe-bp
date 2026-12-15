"""Run configurations shared by the real runtime (runtime/run.py) and the replay (eval/replay_matrix.py).

A configuration is a plain dict:
  name
  caps        per-layer list or global int (number of GPU expert slots), built from a cache rate or a GB budget
  policy      lru | arc | hobbit          nchunks 1 | 3        reorder True | False        clear_stale True | False
  fixed       experts resident from the start and never evicted (Static)
  pred        None, or dict(kind="dump" | "perfect" | "gate_inline" | "tables_inline", tag=..., array=..., horizons=[...], m=k | "p75")
  fetch       optional {lead: n}: only the first n experts of a prediction made `lead` layers ahead are fetched
  protect     optional {lead: n}: the following ones up to rank n are only protected from eviction if resident
              (runtime/engine.py fetch_n / protect_n; suite "av". Without them every predicted expert is fetched.)

Naming of the systems:
  on-demand    no reuse: k slots, every layer loads its experts (the upper bound on loading)
  lru          cache only, no prediction (per-layer pools = ProMoE's LRU baseline; global pool = ours)
  static       ProMoE's Static: the most-used experts of the training split stay resident, 2 extra buffers
  eap          Fate's baseline: activation-path statistics, d = 1
  moe-inf      MoE-Infinity's request-level matching (prediction known before the token starts)
  fate         cross-layer gate, d = 1, fetch the top quarter of experts (75th-percentile rule)
  hobbit       cross-layer gate through the next p = 3 routers
  promoe       ProMoE's MLP, layer-wise (d = 1) and stride (d = 2)
  ours         bounded vote tables + gate; near horizon (d = 1) and with the far horizon added (d = 1, 8)
  perfect      the true future routing
"paper" variants add the system's own cache policy; the plain names share one cache (the common setting), so
only the predictor differs.
"""
import numpy as np


def caps_for(rate, L, E, pools, min_per_layer=1):
    """Cache rate = share of routed experts on the GPU."""
    if pools == "layer": return [max(min_per_layer, int(round(rate * E)))] * L
    return max(1, int(round(rate * L * E)))


def fate_caps(total, L, E, shallow):
    """Fate: the first `shallow` layers fully cached, the rest of the slots split evenly over deeper layers."""
    shallow = min(shallow, max(0, (total - (L - shallow)) // E))
    deep = max(1, (total - shallow * E) // max(L - shallow, 1))
    return [E] * shallow + [deep] * (L - shallow)


def static_set(freq, n_per_layer):
    """freq [L, E] use counts on the training split -> the n most used experts of every layer (keys)."""
    L, E = freq.shape
    return [int(T * E + e) for T in range(L) for e in np.argsort(-freq[T], kind="stable")[:n_per_layer]]


def dump(array, horizons, tag="warm", m=None):
    return dict(kind="dump", tag=tag, array=array, horizons=list(horizons), m=m)


def suite(name, L, E, k, total, freq=None, far=8):
    """total = number of GPU slots the memory setting allows. Returns a list of configurations."""
    rate = total / (L * E)
    per_layer = [max(1, total // L)] * L
    common = dict(policy="lru", nchunks=3, reorder=True, clear_stale=True)
    far = min(far, L - 1)
    C = []
    add = lambda nm, **kw: C.append(dict(dict(common, name=nm, caps=total, pred=None), **kw))
    if name in ("e2", "e3", "e4"):
        add("on-demand", caps=k, nchunks=1)
        add("lru-layer", caps=per_layer)
        add("lru", )
        if freq is not None:
            n_fix = max(0, (total - 2) // L)
            add("static", caps=2, fixed=static_set(freq, n_fix), nchunks=1)
        add("eap", pred=dump("eap", [1], "baselines"))
        add("moe-inf", pred=dump("moe_infinity", [1, far], "baselines"))
        add("fate", pred=dump("gate", [1], m="p75"))
        add("hobbit", pred=dump("gate", [1, 2, 3]))
        add("promoe", pred=dump("mlp", [1], "baselines"))
        add("promoe-stride", pred=dump("mlp", [2], "baselines"))
        add("ours-near", pred=dump("tables", [1]))
        add("ours", pred=dump("tables", [1, far]))
        add("perfect", pred=dict(kind="perfect", horizons=[1]))
        add("perfect-far", pred=dict(kind="perfect", horizons=[1, far]))
    if name in ("e2", "e3", "e4"):                      # each system with its own cache policy as well
        add("fate-paper", caps=fate_caps(total, L, E, 3), policy="arc", nchunks=1, reorder=False, clear_stale=False, pred=dump("gate", [1], m="p75"))
        add("eap-paper", caps=fate_caps(total, L, E, 3), policy="arc", nchunks=1, reorder=False, clear_stale=False, pred=dump("eap", [1], "baselines"))
        add("hobbit-paper", policy="hobbit", nchunks=1, reorder=False, clear_stale=False, pred=dump("gate", [1, 2, 3]))
        add("promoe-paper", caps=per_layer, pred=dump("mlp", [1], "baselines"))
        add("ours-layer", caps=per_layer, pred=dump("tables", [1, far]))
    if name == "e6":                                    # ablation: cache only -> + gate -> + tables -> + far horizon -> + runtime mechanisms
        base = dict(nchunks=1, reorder=False, clear_stale=False)
        add("cache only", **base)
        add("+ gate (d=1)", pred=dump("gate", [1]), **base)
        add("+ tables (d=1)", pred=dump("tables", [1]), **base)
        add("+ far horizon (d=1,%d)" % far, pred=dump("tables", [1, far]), **base)
        add("+ chunked transfers", pred=dump("tables", [1, far]), nchunks=3, reorder=False, clear_stale=False)
        add("+ early preemption", pred=dump("tables", [1, far]), nchunks=3, reorder=False, clear_stale=True)
        add("+ reordered execution", pred=dump("tables", [1, far]), nchunks=3, reorder=True, clear_stale=True)
        add("gate + all mechanisms", pred=dump("gate", [1]))
        add("cache + all mechanisms")
    if name == "e8":                                    # predictors computed for real inside the run
        add("lru")
        add("gate-dump", pred=dump("gate", [1]))
        add("gate-inline", pred=dict(kind="gate_inline", horizons=[1]))
        add("ours-dump", pred=dump("tables", [1, far], "cold"))
        add("ours-inline", pred=dict(kind="tables_inline", horizons=[1, far]))
    if name in ("av", "av2", "av3", "av4"):             # other uses of a far prediction (analysis/avenues.py), for a real run
        h = max(1, k // 2); t = max(1, k // 3)

        def av(nm, kind, fetch, protect=None):
            hs = sorted(set(fetch) | set(protect or {}))
            pred = dict(kind="perfect", horizons=hs) if kind == "perfect" else dump("tables", hs, m=16)
            add(nm, pred=pred, fetch=dict(fetch), protect=dict(protect or {}))
        add("cache only (LRU)")
        if name == "av":
            av("ours: fetch k at d=1", "tables", {1: k})
            av("ours: fetch k at d=1 and 8 (frozen design)", "tables", {1: k, 8: k})
            av("ours: k at d=1; d=8 protects only (k)", "tables", {1: k, 8: 0}, {8: k})
            av("ours: k at d=1; d=8 and 16 protect only (k)", "tables", {1: k, 8: 0, 16: 0}, {8: k, 16: k})
            av(f"ours: tapered k/{h}/{t}/1, rest of k protected", "tables", {1: k, 2: h, 4: t, 8: 1}, {2: k, 4: k, 8: k})
            av("perfect: k at d=1", "perfect", {1: k})
            av("perfect: k at d=1 and 8", "perfect", {1: k, 8: k})
        elif name == "av2":                             # the leads 2 and 4, which av uses only in its tapered configuration
            av("ours: k at d=1 and 2; d=4 and 8 protect only (k)", "tables", {1: k, 2: k, 4: 0, 8: 0}, {4: k, 8: k})
            av("ours: k at d=1; d=2, 4, 8 and 16 protect only (k)", "tables", {1: k, 2: 0, 4: 0, 8: 0, 16: 0}, {2: k, 4: k, 8: k, 16: k})
            av("ours: fetch k at d=1 and 2", "tables", {1: k, 2: k})
        elif name == "av3":                             # the tapered fetch with and without its protection, in one run
            av(f"ours: tapered k/{h}/{t}/1, no protection", "tables", {1: k, 2: h, 4: t, 8: 1})
            av(f"ours: tapered k/{h}/{t}/1, rest of k protected", "tables", {1: k, 2: h, 4: t, 8: 1}, {2: k, 4: k, 8: k})
        else:                                           # av4: protection from the leads 2, 4 and 8, without the lead 16
            av("ours: k at d=1; d=2, 4 and 8 protect only (k)", "tables", {1: k, 2: 0, 4: 0, 8: 0}, {2: k, 4: k, 8: k})
    if name == "smoke":
        add("on-demand", caps=k, nchunks=1); add("lru"); add("ours", pred=dump("tables", [1, far])); add("perfect", pred=dict(kind="perfect", horizons=[1]))
    assert C, name
    return C
