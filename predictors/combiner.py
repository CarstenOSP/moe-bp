"""Per-expert learned combiner: merges the history tables with the heuristic, and prints the ablation of each step.

Default configuration: summed vote tables + the raw heuristic (the table-centred design). The online heuristic
corrector is an option (--correct lms / rls); it adds 1.0-2.2 points but is not a table method.

For target layer T at lookahead d, every expert e gets a score
    s_e = w[T, e] . x_e + b[T, e]
and the prefetch set is the top k (or 2k) by score. After the true set is known, each expert's weights and
bias take one SGD step on the logistic loss (label = e is in the true top-k). Everything is online: predict,
then update, once per (token, layer); no offline training. Each expert has its own weight vector by default
(--weights per-expert; 0.3-0.7 points better than one vector per layer shared by all experts, --weights shared).

Inputs x_e:
  history    --history votes  (default): one column per vote table in votes.py (same-token and cross-token).
             --history ladder          : pairwise vote share, membership in the ladder TAGE answer (tage.py),
                                         and whether the previous token used e at layer T.
  heuristic  the heuristic's logit for e (layer T-d's input through layer T's router), standardised.
             --correct none (default) uses the raw logits. --correct lms / rls first passes them through an
             online linear map to the true router logits (corrector.py).
  bias       b[T, e], learned.

One replay per lookahead scores the steps side by side, each with its own online weights:
  heuristic alone -> history tables alone -> raw heuristic + tables (reported as "combiner" by default).
With a corrector it also scores the corrected heuristic alone and corrected heuristic + tables, and
"combiner" is then the latter.

Early layers. With a lead of d layers, the first d layers of a token (T < d) have no hidden state d layers
earlier, so neither the heuristic nor the same-token tables can predict them. They are predicted from the
previous token only (votes.EarlyTables: previous token id, previous two token ids, previous token's experts at
layer T), through the same kind of combiner. The script therefore reports two sets of numbers: recall on the
layers T >= d (as before), and recall over ALL layers at lead d, which pairs each predictor with an early-layer
predictor: heuristic alone -> popularity only (a learned per-expert bias); corrected heuristic alone -> an
online linear map from the previous token's router logits; anything with tables -> the early tables (plus
that linear map when a corrector is on).

The corrector and the full-logit heuristic input need the trace key xlayer_full (collector flag --full-xlayer).
Without it the script falls back to the heuristic's top-2k logits and no corrector.
"""
import argparse, json, glob, os, sys, time
from multiprocessing import get_context
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headroom import load, true_topk, HORIZONS  # noqa: E402
from tage import TAGE, ranked_topk, parse_tables  # noqa: E402
from votes import VoteTables, EarlyTables, NAMES as VOTE_NAMES, EARLY_NAMES  # noqa: E402
from corrector import LMSCorrector, RLSCorrector  # noqa: E402

G = {}
LADDER_INPUTS = ["base", "tage", "prev"]


def replay(job):
    d, lr, blr = job["d"], job["lr"], job["bias_lr"]
    tk, rk, tok, seq, phase = G["tk"], G["rk"], G["token_id"], G["seq_id"], G["phase"]
    xl, xv, xf, tl = G["xlayer"], G["xlayer_logits"], G.get("xlayer_full"), G["logits"]
    L, E, k = G["L"], G["E"], G["k"]
    k2 = 2 * k
    votes = job["history"] == "votes"
    vt = VoteTables(L, E) if votes else None
    pr = None if votes else TAGE(L, E, k, job["tables"], job["tage_kb"], use_token=True, hit_thresh=0.75, alloc_thresh=0.875, use_alt_on_na=False)
    corr = {"none": None, "lms": LMSCorrector(L, E, job["lms_step"]), "rls": RLSCorrector(L, E, job["forget"])}[job["correct"]] if xf is not None else None
    hist = VOTE_NAMES if votes else LADDER_INPUTS
    H = len(hist)                                      # columns: history 0..H-1, raw heuristic H, corrected heuristic H+1
    h_init = np.ones(H) if votes else np.array([1.0, 1.0, 0.0])
    models = {"tables": list(range(H)), "heur_tables": list(range(H + 1))}
    if corr is not None:
        models["combiner"] = list(range(H)) + [H + 1]
    mask = {m: np.isin(np.arange(H + 2), cols).astype(np.float64) for m, cols in models.items()}
    pe = job["weights"] == "per-expert"                # one weight vector per (layer, expert), or one per layer
    w0 = np.concatenate([h_init, [1.0, 1.0]])
    W = {m: np.tile(mask[m] * w0, (L, E, 1) if pe else (L, 1)) for m in models}
    B = {m: np.zeros((L, E)) for m in models}
    hits = {m: np.zeros(2) for m in list(models) + ["heur", "corrected", "tage"]}
    best = "combiner" if corr is not None else "heur_tables"
    wsum = np.zeros(H + 2); cnt = 0
    # ---- early layers (T < d): predicted from the previous token only
    TE = min(d, L); NE = len(EARLY_NAMES)
    et = EarlyTables(TE, E)
    xmap = LMSCorrector(TE, E, job["lms_step"]) if job["correct"] != "none" else None      # non-table baseline for early layers
    emodels = {"bias": [], "tables": list(range(NE))}
    if xmap is not None:
        emodels.update(map=[NE], tables_map=list(range(NE + 1)))
    emask = {m: np.isin(np.arange(NE + 1), cols).astype(np.float64) for m, cols in emodels.items()}
    We = {m: np.tile(emask[m], (TE, E, 1) if pe else (TE, 1)) for m in emodels}
    Be = {m: np.zeros((TE, E)) for m in emodels}
    ehits = {m: np.zeros(2) for m in emodels}; ecnt = 0
    # ---- optional dump of ranked predictions (top 2k per (token, layer)) for analysis/replay.py; 255 = no prediction
    dump = job.get("dump", False)
    D = {m: np.full((len(tk), L, k2), 255, dtype=np.uint8) for m in ["heur", "combiner"] + (["corrected"] if corr is not None else [])} if dump else {}
    epair = {"bias": "heur", "map": "corrected", ("tables_map" if xmap is not None else "tables"): "combiner"}

    def scale(v):
        t = np.partition(v, -k2)[-k2:] if job["heur_scale"] == "top2k" else v
        return (v - t.mean()) / (t.std() + 1e-6)

    for n in range(len(tk)):
        dec = phase[n] == 1
        same_seq = n > 0 and seq[n - 1] == seq[n]
        prev_set = tk[n - 1] if same_seq else None
        prev_tok = int(tok[n - 1]) if same_seq else -1
        if dec and not same_seq:
            ecnt += TE                                 # no previous token: early layers count as missed
        if same_seq:
            pprev_tok = int(tok[n - 2]) if n > 1 and seq[n - 2] == seq[n] else -1
            for T in range(TE):
                true = tk[n, T]
                y = np.zeros(E); y[true] = 1.0
                Xe = np.zeros((E, NE + 1))
                ekeys = et.keys(T, prev_tok, pprev_tok)
                Xe[:, :NE] = et.votes(T, ekeys, prev_set[T])
                if xmap is not None:
                    hp = tl[n - 1, T].astype(np.float64); etarget = tl[n, T].astype(np.float64)
                    pm = xmap.predict(T, hp)
                    Xe[:, NE] = scale(pm)
                if dec:
                    ecnt += 1
                for m in emodels:
                    Xm = Xe * emask[m]
                    s = ((Xm * We[m][T]).sum(1) if pe else Xm @ We[m][T]) + Be[m][T]
                    if dec or dump:
                        o = np.argsort(-s)
                    if dec:
                        ehits[m] += (y[o[:k]].sum() / k, y[o[:k2]].sum() / k)
                    if dump and epair.get(m) in D:
                        D[epair[m]][n, T] = o[:k2]
                    g = 1.0 / (1.0 + np.exp(-np.clip(s, -30, 30))) - y
                    if pe:
                        We[m][T] -= lr * g[:, None] * Xm
                    else:
                        We[m][T] -= lr * (Xm.T @ g) / E * emask[m]
                    Be[m][T] -= blr * g
                if xmap is not None:
                    xmap.update(T, hp, etarget, pm)
                et.update(T, ekeys, prev_set[T], true)
        for T in range(d, L):
            src = tk[n, T - d]
            true = tk[n, T]
            y = np.zeros(E); y[true] = 1.0
            X = np.zeros((E, H + 2))
            # ---- history inputs
            if votes:
                keys = vt.keys(T, int(tok[n]), prev_tok, rk[n, T - d])
                X[:, :H] = vt.votes(T, keys, src, None if prev_set is None else prev_set[T])
            else:
                keys = pr.keys(T, d, tok[n], rk[n])
                p = pr.predict(T, src, keys)
                v = pr.base.scores(T, src).astype(np.float64)
                X[:, 0] = v / max(v.max(), 1)
                if p["provider"] is not None:
                    X[list(p["prov"]), 1] = 1.0
                if prev_set is not None:
                    X[prev_set[T], 2] = 1.0
            # ---- heuristic inputs
            ids = xl[n, T - d, d - 1, :]
            if xf is None:
                lg = xv[n, T - d, d - 1, :].astype(np.float64)
                mu, sd = lg.mean(), lg.std() + 1e-6
                X[:, H] = (lg.min() - mu) / sd - 1.0
                X[ids, H] = (lg - mu) / sd
            else:
                h = xf[n, T - d, d - 1, :].astype(np.float64)
                X[:, H] = scale(h)
                if corr is not None:
                    target = tl[n, T].astype(np.float64)
                    hc = corr.predict(T, h)
                    X[:, H + 1] = scale(hc)
            # ---- predict
            if dump:
                D["heur"][n, T] = ids
                if corr is not None:
                    D["corrected"][n, T] = np.argsort(-hc)[:k2]
            if dec:
                cnt += 1
                hits["heur"] += (y[ids[:k]].sum() / k, y[ids].sum() / k)
                if corr is not None:
                    o = np.argsort(-hc); hits["corrected"] += (y[o[:k]].sum() / k, y[o[:k2]].sum() / k)
                if not votes:
                    hits["tage"] += (y[list(p["final"])].sum() / k, y[list(p["final2k"])].sum() / k)
                wsum += W[best][T].mean(0) if pe else W[best][T]
            for m in models:
                Xm = X * mask[m]
                s = ((Xm * W[m][T]).sum(1) if pe else Xm @ W[m][T]) + B[m][T]
                if dec or (dump and m == best):
                    o = np.argsort(-s)
                if dec:
                    hits[m] += (y[o[:k]].sum() / k, y[o[:k2]].sum() / k)
                if dump and m == best:
                    D["combiner"][n, T] = o[:k2]
                g = 1.0 / (1.0 + np.exp(-np.clip(s, -30, 30))) - y          # logistic loss, one step
                if pe:
                    W[m][T] -= lr * g[:, None] * Xm
                else:
                    W[m][T] -= lr * (Xm.T @ g) / E * mask[m]
                B[m][T] -= blr * g
            # ---- learn
            if corr is not None:
                corr.update(T, h, target, hc)
            if votes:
                vt.update(T, keys, src, None if prev_set is None else prev_set[T], true)
            else:
                pr.update(T, src, keys, true, p)
    res = dict(d=d)
    for m, v in hits.items():
        if m in models or m == "heur" or (m == "corrected" and corr is not None) or (m == "tage" and not votes):
            res[m], res[m + "_2k"] = float(v[0] / cnt), float(v[1] / cnt)
    if corr is None:
        res["combiner"], res["combiner_2k"] = res["heur_tables"], res["heur_tables_2k"]
        hits["combiner"] = hits["heur_tables"]
    # ---- early layers and all-layer recall at lead d
    res["early"] = {m: [float(v[0] / ecnt), float(v[1] / ecnt)] for m, v in ehits.items()}
    res["early_share"] = ecnt / (cnt + ecnt)
    pair = {"heur": "bias", "corrected": "map", "tables": "tables", "heur_tables": "tables", "combiner": "tables_map" if xmap is not None else "tables"}
    for m, em in pair.items():
        if m in res and em in ehits:
            tot = (hits[m] + ehits[em]) / (cnt + ecnt)
            res[m + "_all"], res[m + "_all_2k"] = float(tot[0]), float(tot[1])
    names = list(hist) + ["heur", "heur_corrected"]
    res["weights_mean"] = {nm: float(w) for nm, w, on in zip(names, wsum / cnt, mask[best]) if on}
    res["state"] = dict(history_rows=vt.rows() if votes else None, history_mb=vt.mb() if votes else (pr.kb() + pr.base.kb()) / 1024,
                        early_rows=et.rows(), early_mb=et.mb(),
                        corrector_numbers_per_layer=corr.numbers_per_layer() if corr is not None else 0, combiner_numbers_per_layer=((H + 1) * E if pe else H + 1) + E)
    if dump:
        res["_dump"] = D
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", default=sorted(glob.glob("traces/OLMoE*__*.npz")))
    ap.add_argument("--history", choices=["votes", "ladder"], default="votes",
                    help="history predictor: summed vote tables (votes.py, unbounded rows) or the ladder TAGE (tage.py, bounded)")
    ap.add_argument("--correct", choices=["none", "lms", "rls"], default="none",
                    help="online correction of the heuristic's logits (corrector.py); off by default; needs xlayer_full in the traces")
    ap.add_argument("--lms-step", type=float, default=0.2)
    ap.add_argument("--forget", type=float, default=0.995, help="forgetting factor for --correct rls")
    ap.add_argument("--tables", default="0:1,1:1,1:2,1:4", help="TAGE tables for --history ladder")
    ap.add_argument("--tage-kb", type=int, default=64, help="TAGE tagged-table budget for --history ladder")
    ap.add_argument("--weights", choices=["per-expert", "shared"], default="per-expert",
                    help="combiner input weights: one vector per (layer, expert), or one per layer shared by all experts")
    ap.add_argument("--lr", type=float, default=0.05, help="SGD step for the input weights")
    ap.add_argument("--bias-lr", type=float, default=0.02, help="SGD step for the per-(layer, expert) bias")
    ap.add_argument("--heur-scale", choices=["top2k", "all"], default="top2k",
                    help="standardise the heuristic's logits with the mean/std of their top 2k (default) or of all experts")
    ap.add_argument("--no-full", action="store_true", help="ignore xlayer_full even if the traces have it (top-2k logits, no corrector)")
    ap.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--dump-predictions", action="store_true",
                    help="write ranked predictions (top 2k per token, layer, horizon) to traces/predictions/<model>__<tag or default>.npz for analysis/replay.py")
    args = ap.parse_args()

    tr, meta = load(args.traces, extra=() if args.no_full else ("xlayer_full",))
    assert "xlayer_logits" in tr, "traces lack xlayer_logits; re-collect with the current collect_traces.py"
    E, k, L = meta["num_experts"], meta["topk"], meta["num_moe_layers"]
    N = len(tr["token_id"]); dec = tr["phase"] == 1
    full = "xlayer_full" in tr
    correct = args.correct if full else "none"
    print(f"model={meta['model']} tokens={N} decode={dec.sum()} layers={L} experts={E} k={k} history={args.history} correct={correct}"
          + ("" if full else "  (no xlayer_full in the traces: top-2k heuristic logits, no corrector; collect with --full-xlayer)"))
    G.update(tk=true_topk(tr["logits"], k), rk=ranked_topk(tr["logits"], k), token_id=tr["token_id"], seq_id=tr["seq_id"], phase=tr["phase"],
             xlayer=tr["xlayer"], xlayer_logits=tr["xlayer_logits"], xlayer_full=tr.get("xlayer_full"), logits=tr["logits"], L=L, E=E, k=k)
    jobs = [dict(d=d, history=args.history, correct=correct, lms_step=args.lms_step, forget=args.forget, tables=parse_tables(args.tables),
                 tage_kb=args.tage_kb, lr=args.lr, bias_lr=args.bias_lr, heur_scale=args.heur_scale, weights=args.weights,
                 dump=args.dump_predictions) for d in args.horizons]
    t0 = time.time()
    with get_context("fork").Pool(min(args.workers, len(jobs))) as pool:
        res = sorted(pool.map(replay, jobs), key=lambda r: r["d"])
    print(f"replayed {len(jobs)} horizons in {time.time()-t0:.0f}s")
    if args.dump_predictions:
        dumps = [r.pop("_dump") for r in res]
        os.makedirs("traces/predictions", exist_ok=True)
        path = f"traces/predictions/{meta['model'].split('/')[-1]}__{args.tag or 'default'}.npz"
        # [N, L, H, 2k] uint8 per predictor; row (n, T, h) is the prediction for layer T made horizons[h] layers earlier
        np.savez(path, horizons=np.array(args.horizons), seq_id=tr["seq_id"], phase=tr["phase"],
                 **{m: np.stack([dd[m] for dd in dumps], axis=2) for m in dumps[0]})
        print(f"saved {path} ({', '.join(dumps[0])})")
    cols = [("heur", "heur"), ("corrected", "corr"), ("tables", "tables"), ("heur_tables", "h+tab"), ("combiner", "comb")]
    cols = [c for c in cols if c[0] in res[0]]
    print(f"{'d':>3} | " + " ".join(f"{lab:>6}" for _, lab in cols) + " | " + " ".join(f"{lab + '2k':>8}" for _, lab in cols))
    for r in res:
        print(f"{r['d']:>3} | " + " ".join(f"{r[c]:6.3f}" for c, _ in cols) + " | " + " ".join(f"{r[c + '_2k']:8.3f}" for c, _ in cols))
    print(f"all layers at lead d (layers T < d predicted from the previous token; they are {' / '.join(format(r['early_share'], '.0%') for r in res)} of lookups)")
    print(f"{'d':>3} | " + " ".join(f"{lab:>6}" for _, lab in cols) + " | " + " ".join(f"{lab + '2k':>8}" for _, lab in cols) + " | early layers only: "
          + " ".join(f"{m:>10}" for m in res[0]["early"]))
    for r in res:
        print(f"{r['d']:>3} | " + " ".join(f"{r[c + '_all']:6.3f}" for c, _ in cols) + " | " + " ".join(f"{r[c + '_all_2k']:8.3f}" for c, _ in cols)
              + " |                   " + " ".join(f"{v[0]:10.3f}" for v in r["early"].values()))
    st = res[0]["state"]
    print(f"state per lookahead: history {st['history_mb']:.2f} MB" + (f" (rows {st['history_rows']})" if st["history_rows"] else "")
          + f"; corrector {st['corrector_numbers_per_layer']} numbers/layer; combiner {st['combiner_numbers_per_layer']} numbers/layer")
    print("mean combiner weights: " + " | ".join(f"d={r['d']}: " + " ".join(f"{nm}:{w:.2f}" for nm, w in r["weights_mean"].items()) for r in res))

    tag = meta["model"].split("/")[-1] + (f"_{args.tag}" if args.tag else "")
    os.makedirs(args.out, exist_ok=True)
    json.dump(dict(meta=meta, args=dict(vars(args), correct=correct), full_heuristic_logits=full, results=res),
              open(f"{args.out}/combiner_{tag}.json", "w"), indent=1, default=float)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    Hs = args.horizons
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    styles = {"heur": ("o-", "C0", "heuristic alone"), "corrected": ("o-", "C4", "corrected heuristic alone"),
              "tables": ("s-", "C1", f"history tables alone ({args.history})"), "heur_tables": ("^-", "C3", "raw heuristic + tables"),
              "combiner": ("D-", "C2", "combiner (corrected heuristic + tables)" if correct != "none" else "combiner (raw heuristic + tables)")}
    for key, (sty, col, lab) in styles.items():
        if key in res[0] and not (key == "heur_tables" and correct == "none"):
            ax.plot(Hs, [r[key] for r in res], sty, color=col, label=lab)
    ax.plot(Hs, [r["heur_2k"] for r in res], "o--", color="C0", alpha=0.6, label="heuristic, prefetch 2k")
    ax.plot(Hs, [r["combiner_2k"] for r in res], "D--", color="C2", alpha=0.6, label="combiner, prefetch 2k")
    ax.plot(Hs, [r["heur_all"] for r in res], "o:", color="C0", label="heuristic, all layers")
    ax.plot(Hs, [r["combiner_all"] for r in res], "D:", color="C2", label="combiner, all layers")
    ax.set_xlabel("lookahead d (layers)"); ax.set_ylabel(f"recall@{k} on decode tokens"); ax.set_xticks(Hs); ax.set_ylim(0, 1)
    ax.set_title(f"{tag}: per-expert combiner"); ax.legend(fontsize=7, loc="lower left")
    plt.tight_layout(); plt.savefig(f"{args.out}/combiner_{tag}.png", dpi=140)
    print(f"saved {args.out}/combiner_{tag}.json and .png")


if __name__ == "__main__":
    main()
