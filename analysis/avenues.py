"""Exploratory replay (not part of the frozen protocol): other ways to use a far prediction than fetching k experts.

  fetch_n[d]    how many of the predictor's ranked experts are fetched at lead d (the frozen design: k at every lead)
  protect_n[d]  how many are protected: a predicted expert that is already on the GPU is marked as wanted and is not
                evicted until its layer has run. Costs no link time. (Fetched experts are protected too.)

Runs the engine-driven replay (analysis/sim.py) with an Engine subclass, so runtime/engine.py is untouched.

  python analysis/avenues.py --model ds-moe-16b --set promoe [--workers 4]
"""
import argparse, json, os, sys
from multiprocessing import get_context

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("analysis", "eval", "runtime"): sys.path.insert(0, os.path.join(ROOT, d_))
import sim, protocol  # noqa: E402
from engine import Engine  # noqa: E402


class AvEngine(Engine):
    fetch_n, protect_n = {}, {}

    def prefetch(self, keys, want):
        d = want - self.pos
        nf = self.fetch_n.get(d, len(keys)); npr = max(nf, self.protect_n.get(d, 0))
        if nf: super().prefetch(keys[:nf], want)
        for key in keys[nf:npr]:
            key = int(key)
            if key in self.slot and key not in self.fixed: self.pool(key).use(key, want, predicted=True)


sim.Engine = AvEngine


def work(job):
    cfg = job["cfg"]
    if not sim.available(cfg): return None
    AvEngine.fetch_n, AvEngine.protect_n = job["fetch"], job["protect"]
    r = sim.simulate(cfg)
    return dict(name=job["name"], tok_s=1e3 / r["ms_per_token"], transfers=r["transfers_per_token"], wasted=r["wasted_share"], hit=r["hit_rate"], loading=r["loading_share"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ds-moe-16b"); ap.add_argument("--set", default="promoe")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--profile", default=None, help="profile JSON to use when the model has none in the results directory"); ap.add_argument("--tag", default="warm", help="dump tag of the table predictor (e.g. r20 = 2^20-row tables)"); ap.add_argument("--limit-seqs", type=int, default=None)
    args = ap.parse_args()
    short = protocol.MODELS[args.model]["id"].split("/")[-1]
    G = sim.load_unit(short, args.set, tags=tuple(dict.fromkeys((args.tag, "warm", "baselines"))), limit_seqs=args.limit_seqs)
    if G["profile"] is None and args.profile: G["profile"] = json.load(open(args.profile))
    L, E, k = G["L"], G["E"], G["k"]; pr = G["profile"]; base = sim.base_cfg()
    total = min(int((24 - pr["non_expert_gb"] - 1.5) * 1e9 // (G["expert_mb"] * 1e6)), L * E)
    if total >= L * E: total = L * E // 4
    common = dict(base, caps=total, policy="lru", nchunks=3, reorder=True, clear_stale=True, m=16)
    h = max(1, k // 2); t = max(1, k // 3); jobs = []

    def add(name, pred, fetch, protect=None):
        protect = protect or {}
        hs = sorted(set(fetch) | set(protect))
        jobs.append(dict(name=name, fetch=fetch, protect=protect, cfg=dict(common, pred=pred if hs else "none", horizons=hs, name=name, m=k if pred == "perfect" else 16)))

    T = f"{args.tag}/tables"
    add("cache only (LRU)", "none", {})
    add("gate: fetch k at d=1", "warm/gate", {1: k})
    add("ours: fetch k at d=1", T, {1: k})
    add("ours: fetch k at d=1 and 8 (frozen design)", T, {1: k, 8: k})
    for n in sorted({1, 2, h}): add(f"ours: k at d=1, top {n} at d=8", T, {1: k, 8: n})
    add("ours: k at d=1; d=8 protects only (k)", T, {1: k, 8: 0}, {8: k})
    add("ours: k at d=1; d=8 protects only (2k)", T, {1: k, 8: 0}, {8: 2 * k})
    add("ours: k at d=1; d=8 and 16 protect only (k)", T, {1: k, 8: 0, 16: 0}, {8: k, 16: k})
    add("ours: k at d=1; d=2,4,8 protect only (k)", T, {1: k, 2: 0, 4: 0, 8: 0}, {2: k, 4: k, 8: k})
    add("ours: k at d=1, top 1 at d=8, rest of k protected", T, {1: k, 8: 1}, {8: k})
    add("ours: k at d=1 and 2", T, {1: k, 2: k})
    add("ours: k at d=1 and 4", T, {1: k, 4: k})
    add("ours: k at d=1, 2 and 4", T, {1: k, 2: k, 4: k})
    add("ours: k at d=1; d=4 protects only (k)", T, {1: k, 4: 0}, {4: k})
    add(f"ours: k at d=1, top {h} at d=2", T, {1: k, 2: h})
    add(f"ours: tapered k/{h}/{t}/1 at d=1/2/4/8", T, {1: k, 2: h, 4: t, 8: 1})
    add(f"ours: tapered k/{h}/{t}/1, rest of k protected", T, {1: k, 2: h, 4: t, 8: 1}, {2: k, 4: k, 8: k})
    add("ours: k at d=1, also protect ranks k+1..2k at d=1", T, {1: k}, {1: 2 * k})
    add("perfect: k at d=1", "perfect", {1: k})
    add("perfect: k at d=1; d=8 protects only", "perfect", {1: k, 8: 0}, {8: k})
    add("perfect: k at d=1 and 8", "perfect", {1: k, 8: k})
    with get_context("fork").Pool(min(args.workers, len(jobs))) as pool: res = [r for r in pool.map(work, jobs, chunksize=1) if r]
    lru = res[0]["tok_s"]
    print(f"{short} / {args.set} [{args.tag}]: {total} slots, {int((G['phase'] == 1).sum())} decode tokens, link {base['gb_per_s']:.1f} GB/s")
    for r in res: print(f"  {r['name']:52s} {r['tok_s']:6.2f} tok/s  x{r['tok_s'] / lru:.3f}  transfers/token {r['transfers']:5.1f}  wasted {r['wasted']:.0%}  hit {r['hit']:.3f}")
    os.makedirs(os.path.join(protocol.RESULTS, "avenues"), exist_ok=True)
    json.dump(dict(model=short, set=args.set, slots=total, rows=res), open(os.path.join(protocol.RESULTS, "avenues", f"{short}__{args.set}" + ("" if args.tag == "warm" else f"__{args.tag}") + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
