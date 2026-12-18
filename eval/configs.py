"""Configurations of the timed runs (runtime/run.py).

A configuration is a plain dict:
  name
  caps        number of GPU expert slots (one LRU cache shared by all layers)
  nchunks     pieces an expert is copied in
  pred        None (no prediction), dict(kind="perfect", leads=[...]) (the true routing), or
              dict(kind="file", tag=..., array=..., leads=[...], m=...): predictions read from
              traces/predictions/<model>__<set>__<tag>.npz, array `array` (`warm`/`tables`: our predictor,
              `heuristic`/`gate`: the heuristic, `baselines`/`mlp`: ProMoE's MLP); m = experts taken per prediction,
              best first ("p75": the top quarter of a layer's experts; None: k)
  fetch       optional {lead: n}: only the first n experts of a prediction made `lead` layers ahead are fetched
  protect     optional {lead: n}: the following ones up to rank n are only protected from eviction if they are in
              the cache (runtime/engine.py fetch_n / protect_n. Without them every predicted expert is fetched.)

Suites (one run of runtime/run.py each; every suite has its own LRU baseline):
  prior     the predictors of the prior systems
              lru           cache only, no prediction
              fate          the heuristic at lead 1, fetching the top quarter of the layer's experts
              hobbit        the heuristic for the next three layers
              promoe        ProMoE's MLP at lead 1
  leads     our predictor and the perfect predictor: fetch k at lead 1, fetch k at leads 1 and 8, fetch k at lead 1
            with lead 8 only protecting, the tapered fetch with protection
  tapered   the tapered fetch with and without protection
  protect   fetch k at lead 1; leads 2, 4 and 8 only protect
"""
SUITES = ("prior", "leads", "tapered", "protect")


def file(array, leads, tag, m=None):
    return dict(kind="file", tag=tag, array=array, leads=list(leads), m=m)


def suite(name, k, total):
    """k = experts a layer uses per token, total = number of GPU slots. Returns a list of configurations."""
    C = []
    add = lambda nm, **kw: C.append(dict(dict(nchunks=3, name=nm, caps=total, pred=None), **kw))
    if name == "prior":
        add("lru")
        add("fate", pred=file("gate", [1], "heuristic", m="p75"))
        add("hobbit", pred=file("gate", [1, 2, 3], "heuristic"))
        add("promoe", pred=file("mlp", [1], "baselines"))
        return C
    h = max(1, k // 2); t = max(1, k // 3)             # the tapered fetch: k, k/2, k/3 and one expert at leads 1, 2, 4 and 8

    def ours(nm, kind, fetch, protect=None):           # our predictor (or the perfect one): fetching and protecting by lead
        leads = sorted(set(fetch) | set(protect or {}))
        pred = dict(kind="perfect", leads=leads) if kind == "perfect" else file("tables", leads, "warm", m=16)
        add(nm, pred=pred, fetch=dict(fetch), protect=dict(protect or {}))
    add("cache only (LRU)")
    if name == "leads":
        ours("ours: fetch k at d=1", "tables", {1: k})
        ours("ours: fetch k at d=1 and 8", "tables", {1: k, 8: k})
        ours("ours: k at d=1; d=8 protects only (k)", "tables", {1: k, 8: 0}, {8: k})
        ours(f"ours: tapered k/{h}/{t}/1, rest of k protected", "tables", {1: k, 2: h, 4: t, 8: 1}, {2: k, 4: k, 8: k})
        ours("perfect: k at d=1", "perfect", {1: k})
        ours("perfect: k at d=1 and 8", "perfect", {1: k, 8: k})
    elif name == "tapered":
        ours(f"ours: tapered k/{h}/{t}/1, no protection", "tables", {1: k, 2: h, 4: t, 8: 1})
        ours(f"ours: tapered k/{h}/{t}/1, rest of k protected", "tables", {1: k, 2: h, 4: t, 8: 1}, {2: k, 4: k, 8: k})
    else:
        assert name == "protect", name
        ours("ours: k at d=1; d=2, 4 and 8 protect only (k)", "tables", {1: k, 2: 0, 4: 0, 8: 0}, {2: k, 4: k, 8: k})
    return C
