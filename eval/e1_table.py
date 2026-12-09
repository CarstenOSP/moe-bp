"""E1: prediction accuracy against lead, per model and predictor, in each paper's definition, with the published
numbers beside the reproduced ones (plan.md section 5, WP-C "done when").

Reads <results>/fast_<model>__<set>_{warm,cold}.json (gate, tables, tables + gate) and
<results>/baselines_<model>.json (ProMoE MLP, EAP, MoE-Infinity matching) and writes
<results>/e1.json, <results>/e1.txt and docs/figures/e1_<model>.pdf.

  python eval/e1_table.py
"""
import json, os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "eval"))
import protocol  # noqa: E402

R = protocol.RESULTS
# published accuracy anchors: (paper, what, model, set, predictor, lookahead, metric, published value)
ANCHORS = [
    ("Fate", "cross-layer gate, top-k (decode)", "qwen1.5-moe", "fate-decode", "gate", 1, "acc_k", 0.7879),
    ("Fate", "cross-layer gate, 75th-percentile rule", "qwen1.5-moe", "fate-decode", "gate", 1, "fate_p75", 0.9715),
    ("Fate", "cross-layer gate, top-k (decode)", "ds-moe-16b", "fate-decode", "gate", 1, "acc_k", 0.7879),
    ("Fate", "cross-layer gate, 75th-percentile rule", "ds-moe-16b", "fate-decode", "gate", 1, "fate_p75", 0.9715),
    ("HOBBIT", "gate, next layer, top-1 (reading b: in true top-k)", "mixtral", "hobbit", "gate", 1, "hobbit_b", 0.96),
    ("HOBBIT", "gate, next layer, top-1 (reading a: equals true top-1)", "mixtral", "hobbit", "gate", 1, "hobbit_a", 0.96),
    ("HOBBIT", "gate, 2 layers ahead, top-1 (b)", "mixtral", "hobbit", "gate", 2, "hobbit_b", 0.90),
    ("HOBBIT", "gate, 3 layers ahead, top-1 (b)", "mixtral", "hobbit", "gate", 3, "hobbit_b", 0.90),
    ("ProMoE", "MLP, layer-wise (average of DS-16B and Qwen2-57B)", "ds-moe-16b", "split", "mlp", 1, "acc_k", 0.847),
    ("ProMoE", "MLP, stride (about 5 points lower)", "ds-moe-16b", "split", "mlp", 2, "acc_k", 0.797),
    ("ProMoE", "MLP, layer-wise (no figure published for this model; shown: DS-16B / Qwen2-57B average)", "qwen1.5-moe", "split", "mlp", 1, "acc_k", 0.847),
    ("ProMoE", "MLP, layer-wise (no figure published for this model; shown: DS-16B / Qwen2-57B average)", "dsv2-lite-chat", "split", "mlp", 1, "acc_k", 0.847),
    ("ProMoE", "MLP, layer-wise (no figure published for this model; shown: DS-16B / Qwen2-57B average)", "mixtral", "split", "mlp", 1, "acc_k", 0.847),
]
LABEL = {"gate": "cross-layer gate (Fate, HOBBIT)", "mlp": "MLP (ProMoE)", "eap": "EAP, frozen statistics (Fate's baseline)", "eap_online": "EAP, online counters",
         "moe_infinity": "request matching (MoE-Infinity)", "tables_only": "vote tables alone (ours)", "tables": "vote tables + gate (ours)", "tables_cold": "vote tables + gate, cold start"}


def load(model):
    short = protocol.MODELS[model]["id"].split("/")[-1]
    out = {}                                               # set -> predictor -> d -> section -> metrics
    sets = protocol.DEV_SETS + protocol.TEST_SETS + ["dev"]
    for s in sets:
        for tag in ("warm", "cold"):
            p = os.path.join(R, f"fast_{short}__{s}_{tag}.json")
            if not os.path.exists(p): continue
            j = json.load(open(p))
            for nm, sc in j["scores"].items():
                key = nm if tag == "warm" or s.startswith("dev") else nm + "_cold"
                if tag == "cold" and not s.startswith("dev") and nm != "tables": continue
                out.setdefault(s, {})[key] = {int(d): v for d, v in sc.items()}
    p = os.path.join(R, f"baselines_{short}.json")
    base = json.load(open(p)) if os.path.exists(p) else None
    if base:
        for s, sc in base["scores"].items():
            for nm, v in sc.items(): out.setdefault(s, {})[nm] = {int(d): x for d, x in v.items()}
    pf = os.path.join(R, f"baselines_{short}_far.json")              # supplementary run: MLP at more lookaheads
    if base and os.path.exists(pf):
        far = json.load(open(pf))
        for s, sc in far["scores"].items():
            for d, x in sc["mlp"].items():
                if x["all"]["coverage"] > 0 and out.get(s, {}).get("mlp", {}).get(int(d), {"all": {"coverage": 0}})["all"]["coverage"] == 0: out[s]["mlp"][int(d)] = x
        base["mlp"] += [m for m in far["mlp"] if m["d"] not in {x["d"] for x in base["mlp"]}]
    return out, base


def main():
    res = {}; lines = []
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(os.path.join(ROOT, "docs", "figures"), exist_ok=True)
    for model, spec in protocol.MODELS.items():
        sc, base = load(model)
        if not sc: continue
        res[model] = dict(scores=sc, mlp=base["mlp"] if base else None)
        lines.append(f"\n=== {model} ({spec['id']}, {spec['role']}) ===")
        for s in sc:
            ds = sorted({d for p in sc[s].values() for d in p})
            lines.append(f"-- {s}: accuracy |top-k predicted ∩ true| / k on decode tokens, layers T >= d (all layers in brackets)")
            lines.append(f"{'predictor':42s} " + " ".join(f"{'d=' + str(d):>13s}" for d in ds))
            for nm in ("gate", "eap", "eap_online", "moe_infinity", "mlp", "tables_only", "tables_cold", "tables"):
                if nm not in sc[s]: continue
                cells = []
                for d in ds:
                    v = sc[s][nm].get(d)
                    if v is None or v["late"]["n"] == 0 or v["late"]["coverage"] == 0: cells.append(f"{'-':>13s}" if (v is None or v["all"]["coverage"] == 0) else f"{'':>6s}({v['all']['acc_k']:.3f})")
                    else: cells.append(f" {v['late']['acc_k']:.3f}({v['all']['acc_k']:.3f})")
                lines.append(f"{LABEL[nm]:42s} " + " ".join(cells))
        if base:
            for lg in base["mlp"]:
                e = lg["epochs"][-1]
                lines.append(f"   MLP d={lg['d']}: {lg['params_per_layer'] / 1e6:.2f} M parameters per layer, trained on {lg['n_train_tokens']} tokens in {e['seconds']:.0f}s; "
                             f"accuracy on its own 10% split {e['eval_acc']:.3f} (train {e['train_acc']:.3f})")
        # figure: accuracy vs lead on the model's main test set
        main_set = next((s for s in ("promoe", "hobbit", "dev") if s in sc), list(sc)[0])
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for nm, style in (("gate", "o-"), ("mlp", "s-"), ("eap", "v-"), ("moe_infinity", "x-"), ("tables_only", "^--"), ("tables", "D-")):
            if nm not in sc[main_set]: continue
            pts = [(d, v["all"]["acc_k"]) for d, v in sorted(sc[main_set][nm].items()) if v["all"]["coverage"] > 0]
            if pts: ax.plot([p[0] for p in pts], [p[1] for p in pts], style, label=LABEL[nm])
        ax.set_xlabel("lead d (layers ahead)"); ax.set_ylabel("accuracy, all layers (decode tokens)"); ax.set_ylim(0, 1); ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels(["1", "2", "4", "8", "16"]); ax.grid(alpha=0.3)
        ax.set_title(f"{spec['id'].split('/')[-1]} / {main_set}", fontsize=9); ax.legend(fontsize=7, loc="lower left")
        plt.tight_layout(); plt.savefig(os.path.join(ROOT, "docs", "figures", f"e1_{model}.pdf")); plt.close(fig)
    # ---- published / reproduced
    lines.append("\n=== published vs reproduced ===")
    lines.append(f"{'paper':7s} {'quantity':52s} {'our model / set':28s} {'published':>9s} {'reproduced':>10s} {'diff (points)':>13s}")
    anchors = []
    for paper, what, model, s, pred, d, metric, pub in ANCHORS:
        if model not in res: continue
        if s == "split":
            lg = next((x for x in (res[model]["mlp"] or []) if x["d"] == d), None)
            got = lg["epochs"][-1]["eval_acc"] if lg else None
        else:
            v = res[model]["scores"].get(s, {}).get(pred, {}).get(d)
            got = v["late"][metric] if v else None
        if got is None: continue
        anchors.append(dict(paper=paper, what=what, model=model, set=s, d=d, metric=metric, published=pub, reproduced=got, diff_points=(got - pub) * 100))
        lines.append(f"{paper:7s} {what:52s} {model + ' / ' + s:28s} {pub:9.3f} {got:10.3f} {(got - pub) * 100:+13.1f}")
    json.dump(dict(models=res, anchors=anchors), open(os.path.join(R, "e1.json"), "w"), indent=1)
    open(os.path.join(R, "e1.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
