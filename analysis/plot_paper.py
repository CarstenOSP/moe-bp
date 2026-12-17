"""Paper figures from the measured runs on the RTX A6000 server (results/a6000), sized for a two-column page (6.75 in).

  python analysis/plot_paper.py            writes docs/figures/paper_accuracy.pdf and paper_speed.pdf (and .png)
  python analysis/plot_paper.py numbers    also prints the numbers the Results section quotes

No titles inside the figures; the captions carry them. Every gain is relative to the LRU baseline of the same run.
Repeats timed while other jobs loaded the machine are left out, as in analysis/plot_a6000_talk.py.
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_a6000_talk import RES, FIG, BLUE, ORANGE, AQUA, GREY, INK, INK2, GRID, EXCLUDE, EXCLUDE_REPEATS, CURVES, speed, clean

MODELS = [("OLMoE-1B-7B-0924-Instruct", "OLMoE-1B-7B"), ("Qwen1.5-MoE-A2.7B-Chat", "Qwen1.5-MoE-A2.7B"), ("DeepSeek-V2-Lite-Chat", "DeepSeek-V2-Lite")]
TAG, SET, WIDTH = "a6000_r250", "promoe", 6.75
LEADS = (1, 2, 4, 8)                # leads on the accuracy figure
# (label, colour, hatched, suite, configuration name or "start*end")
ROWS = [("Fate", ORANGE, False, "e2", "fate"),
        ("HOBBIT", ORANGE, False, "e2", "hobbit"),
        ("ProMoE", AQUA, False, "e2", "promoe"),
        ("fetch $k$ at $d$=1", BLUE, True, "av", "ours: fetch k at d=1"),
        ("fetch $k$ at $d$=1 and 8", BLUE, True, "av", "ours: fetch k at d=1 and 8*"),
        ("tapered fetch at $d$=1, 2, 4, 8", BLUE, True, "av3", "ours: tapered*no protection"),
        ("tapered fetch, rest protected", BLUE, False, "av3", "ours: tapered*rest of k protected"),
        ("$k$ at $d$=1; $d$=2, 4, 8 only protect", BLUE, False, "av4", "ours: k at d=1; d=2, 4 and 8 protect only (k)"),
        ("perfect predictor: $k$ at $d$=1 and 8", GREY, False, "av", "perfect: k at d=1 and 8")]
CUTS = (5.5, 0.5)                  # lines between prior systems, ours and the perfect predictor (y positions, top row = 8)
D1, D18, TAPER, TAPER_P, P248, PERFECT = (r[4] for r in ROWS[3:])     # configuration names, for numbers()
TTFT = lambda rep: 1000 * sum(p["ttft"] for p in rep["prompts"]) / len(rep["prompts"])
_cache = {}


def run(short, suite, tag=TAG):
    key = (short, suite, tag)
    if key not in _cache: _cache[key] = json.load(open(os.path.join(RES, f"run_{short}__{SET}__{suite}_{tag}.json")))["results"]
    return _cache[key]


def kept(short, suite, name, tag=TAG):
    """The repeats of one configuration that were timed on a quiet machine."""
    res = run(short, suite, tag)
    if name not in res:
        pre, suf = name.split("*") if "*" in name else (name, "")
        name = next(n for n in res if n.startswith(pre) and n.endswith(suf))
    return [r for i, r in enumerate(res[name]["repeats"])
            if not (tag == TAG and suite == "av" and (short, name, i) in EXCLUDE) and not (tag == TAG and (suite, short, i) in EXCLUDE_REPEATS)]


def lru_name(short, suite, tag=TAG): return next(n for n in run(short, suite, tag) if n in ("cache only (LRU)", "lru"))
def mean(v): return sum(v) / len(v)
def tok_s(short, suite, name, tag=TAG): return mean([speed(r) for r in kept(short, suite, name, tag)])
def gain(short, suite, name, tag=TAG): return 100 * (tok_s(short, suite, name, tag) / tok_s(short, suite, lru_name(short, suite, tag), tag) - 1)


def scores(short, part="all"):
    """predictor -> [(d, accuracy)] on decode tokens. part "all": every layer, a layer without a prediction counts as a miss;
    "late": only the layers T >= d; "early": only the layers T < d, which are predicted across a token boundary.
    ProMoE's MLP comes from the supplementary build trained for leads 1, 2, 4 and 8 (baselines/build.py --mlp-horizons 1 2 4 8
    --suffix _mlp8); the timed runs use the lead-1 MLP of the first build. "gate" and "mlp" are the versions extended across
    token boundaries (baselines/cross_token.py): for T < d they predict from the previous token's layer L+T-d. The versions
    that make no prediction for T < d are kept as "gate_same" and "mlp_same"."""
    sc = dict(json.load(open(os.path.join(RES, f"fast_{short}__{SET}_warm.json")))["scores"])
    sc.update(json.load(open(os.path.join(RES, f"baselines_{short}_mlp8.json")))["scores"][SET])
    xt = json.load(open(os.path.join(RES, f"baselines_{short}_xt.json")))["scores"]
    sc["gate_same"], sc["mlp_same"], sc["gate"], sc["mlp"] = sc["gate"], sc["mlp"], xt["gate_xt"], xt["mlp_xt"]
    return {nm: sorted((int(d), x[part]["acc_k"]) for d, x in v.items() if x["all"]["coverage"] > 0 and int(d) in LEADS and x.get(part) and x[part]["acc_k"] is not None)
            for nm, v in sc.items()}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK, "pdf.fonttype": 42, "hatch.linewidth": 1.1, "hatch.color": "white", "mathtext.default": "it"})


def save(fig, name):
    for ext in ("pdf", "png"): fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig); print("wrote", os.path.join("docs", "figures", name + ".{pdf,png}"))


def accuracy():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.25), sharey=True)
    for ax, (short, title) in zip(axes, MODELS):
        sc = scores(short)
        for nm, lab, col, ls, mk in CURVES:
            pts = sc.get(nm)
            if not pts: continue
            ax.plot([d for d, _ in pts], [a for _, a in pts], linestyle=ls, color=col, linewidth=1.5, marker=mk, markersize=5, markeredgecolor="white",
                    markeredgewidth=0.9, solid_capstyle="round", zorder=4 if nm == "tables" else 3, clip_on=False)
        ax.set_xscale("log", base=2); ax.set_xticks(list(LEADS)); ax.set_xticklabels([str(d) for d in LEADS]); ax.minorticks_off()
        ax.set_xlim(0.9, 8.9); ax.set_ylim(0, 1); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
        ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0); clean(ax)
        ax.set_title(title, fontsize=8, loc="left", pad=4, color=INK, fontweight="bold"); ax.set_xlabel("lead $d$ (layers ahead)")
    axes[0].set_ylabel("prediction accuracy")
    labels = {"tables": "vote tables + heuristic (ours)", "tables_only": "vote tables alone", "gate": "heuristic (Fate, HOBBIT)", "mlp": "MLP (ProMoE)"}
    fig.legend(handles=[Line2D([], [], color=col, linestyle=ls, linewidth=1.5, marker=mk, markersize=5, markeredgecolor="white", markeredgewidth=0.9, label=labels[nm])
                        for nm, _, col, ls, mk in CURVES], loc="upper left", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.0, 1.0), handlelength=2.6, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.2)
    save(fig, "paper_accuracy")


def speed_bars():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.75), sharey=True, sharex=True)
    ys = list(range(len(ROWS)))[::-1]
    for ax, (short, title) in zip(axes, MODELS):
        for y, (lab, col, hatched, suite, name) in zip(ys, ROWS):
            v = gain(short, suite, name)
            ax.barh(y, v, height=0.64, color=col, linewidth=0, zorder=3, hatch="////" if hatched else None, edgecolor="white" if hatched else None)
            ax.text(v + 0.7, y, f"+{v:.1f}%", va="center", ha="left", fontsize=7, color=INK, zorder=4)
        ax.set_title(title, fontsize=8, loc="left", pad=4, color=INK, fontweight="bold")
        ax.set_xlim(0, 47); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xticklabels(["0", "10%", "20%", "30%", "40%"])
        ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0); clean(ax)
        for cut in CUTS: ax.axhline(cut, color="#c8c8c8", linewidth=0.7, zorder=1)
        ax.set_ylim(-0.6, len(ROWS) - 0.4)
    axes[0].set_yticks(ys); axes[0].set_yticklabels([r[0] for r in ROWS], fontsize=7.5)
    axes[1].set_xlabel("decode speedup over the LRU cache alone")
    fig.legend(handles=[Patch(facecolor=ORANGE, label="heuristic (Fate, HOBBIT)"), Patch(facecolor=AQUA, label="MLP (ProMoE)"),
                        Patch(facecolor=BLUE, hatch="////", edgecolor="white", label="ours, fetch only"), Patch(facecolor=BLUE, label="ours, fetch plus protection"),
                        Patch(facecolor=GREY, label="perfect predictor")],
               loc="upper left", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.0, 1.0), handlelength=1.3, handleheight=0.9, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=1.0)
    save(fig, "paper_speed")


def numbers():
    f = lambda v: "/".join(f"{x:+.1f}" for x in v)
    print("\nrepeats kept and gain over LRU at 25% (OLMoE / Qwen1.5 / DeepSeek-V2-Lite)")
    for lab, _, _, suite, name in ROWS + [("k at d=1; d=8 protects only", 0, 0, "av", "ours: k at d=1; d=8 protects only (k)"),
                                          ("k at d=1; d=8 and 16 protect", 0, 0, "av", "ours: k at d=1; d=8 and 16 protect only (k)"),
                                          ("perfect: k at d=1", 0, 0, "av", "perfect: k at d=1"), ("ProMoE, per-layer cache", 0, 0, "e2", "promoe-paper"), ("Fate, own cache", 0, 0, "e2", "fate-paper"),
                                          ("HOBBIT, own cache", 0, 0, "e2", "hobbit-paper")]:
        print(f"  {lab:42s} {f([gain(s, suite, name) for s, _ in MODELS]):22s} repeats {[len(kept(s, suite, name)) for s, _ in MODELS]}")
    g = lambda suite, name: [gain(s, suite, name) for s, _ in MODELS]
    diff = lambda a, b: f([x - y for x, y in zip(a, b)])
    best, d1 = g("av4", P248), g("av", D1)
    print("  protect 2,4,8 minus ProMoE (shared cache):", diff(best, g("e2", "promoe")), " minus ProMoE per-layer:", diff(best, g("e2", "promoe-paper")))
    print("  d=1 minus ProMoE (shared):", diff(d1, g("e2", "promoe")), "  d=1 and 8 minus d=1:", diff(g("av", D18), d1), "  tapered minus d=1:", diff(g("av3", TAPER), d1))
    print("  protection added to taper:", diff(g("av3", TAPER_P), g("av3", TAPER)), "  protect 2,4,8 minus d=1:", diff(best, d1), "  perfect minus protect 2,4,8:", diff(g("av", PERFECT), best))
    print("  protect 8,16 minus ProMoE per-layer:", diff(g("av", "ours: k at d=1; d=8 and 16 protect only (k)"), g("e2", "promoe-paper")))
    print("\nLRU decode tok/s by run at 25%:")
    for s, t in MODELS: print(f"  {t:20s} " + " ".join(f"{su}:{tok_s(s, su, lru_name(s, su)):.2f}" for su in ("av", "e2", "av2", "av3", "av4")))
    print("\ncache sweep (12.5% / 25% / 50%): LRU tok/s, then gains")
    tags = ("a6000_r125", "a6000_r250", "a6000_r500")
    for s, t in MODELS:
        print(f"  {t:20s} LRU " + " / ".join(f"{tok_s(s, 'av', lru_name(s, 'av', tg), tg):.1f}" for tg in tags))
        for name in ("ours: fetch k at d=1", "ours: fetch k at d=1 and 8*", "ours: tapered*rest of k protected", "ours: k at d=1; d=8 protects only (k)",
                     "ours: k at d=1; d=8 and 16 protect only (k)", "perfect: k at d=1 and 8"):
            print(f"      {name:46s} " + " / ".join(f"{gain(s, 'av', name, tg):+.1f}" for tg in tags))
    print("\nprefill at 25%: LRU time to first token (ms), share of it spent waiting for experts, change with each configuration")
    for s, t in MODELS:
        l = kept(s, "av", lru_name(s, "av")); base = mean([TTFT(r) for r in l])
        wait = mean([sum(p["stall_prefill"] for p in r["prompts"]) / sum(p["ttft"] for p in r["prompts"]) for r in l])
        ch = lambda suite, name: 100 * (mean([TTFT(r) for r in kept(s, suite, name)]) / mean([TTFT(r) for r in kept(s, suite, lru_name(s, suite))]) - 1)
        print(f"  {t:20s} LRU {base:.0f} ms, waiting {wait:.0%};  d=1 {ch('av', D1):+.1f}%  protect 2,4,8 {ch('av4', P248):+.1f}%  "
              f"protect 8,16 {ch('av', 'ours: k at d=1; d=8 and 16 protect only (k)'):+.1f}%  ProMoE {ch('e2', 'promoe'):+.1f}%  ProMoE per-layer {ch('e2', 'promoe-paper'):+.1f}%  "
              f"perfect d=1 and 8 {ch('av', PERFECT):+.1f}%")
    for part, what in (("all", "all layers"), ("late", "layers T >= d only"), ("early", "layers T < d only (predicted across a token boundary)")):
        print(f"\naccuracy on decode tokens, {what}; gate and mlp predict across token boundaries, gate_same and mlp_same do not")
        for s, t in MODELS:
            for nm, pts in scores(s, part).items():
                if pts and nm in ("tables", "tables_only", "gate", "mlp", "gate_same", "mlp_same"): print(f"  {t:20s} {nm:12s} " + " ".join(f"d={d}:{a:.3f}" for d, a in pts))


if __name__ == "__main__":
    style(); os.makedirs(FIG, exist_ok=True)
    accuracy(); speed_bars()
    if "numbers" in sys.argv[1:]: numbers()
