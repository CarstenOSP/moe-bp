"""Talk figures from the measured runs on the RTX A6000 server (results/a6000), without captions or notes on them.

  python analysis/plot_a6000_talk.py

Writes to docs/figures:
  avenues_a6000_r250.{pdf,png}     gain in decode speed over the LRU cache, suite "av" at cache rate 0.25, one panel per model
  e1_a6000.{pdf,png}               prediction accuracy against lead d (the E1 curves), one panel per model
  e1_a6000_<model>.{pdf,png}       the same curve, one file per model
With an argument, one figure in its own file:
  no16     avenues_a6000_r250_no16     configurations without lead-16 predictions: suites av, av3 (tapered fetch with and
                                       without protection) and av4 (protection at leads 2, 4 and 8)
  story    avenues_a6000_r250_story    four bars; the protection bar is suite av2 (protection at every longer lead)
  short    avenues_a6000_r250_short    four bars, all from suite av
  four     avenues_a6000_r250_4models  suite av with Qwen3-30B as a fourth panel
  sweep    sweep_a6000                 gain over LRU at cache rates 0.125, 0.25 and 0.5

Every gain is relative to the LRU baseline of the same run. Repeats that were timed while other jobs loaded the machine's
CPUs are left out (EXCLUDE, EXCLUDE_REPEATS); they are still in the result files.
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, os.environ.get("MOE_BP_RESULTS", "results/a6000"))
FIG = os.path.join(ROOT, "docs", "figures")
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#a8a8a8"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = [("olmoe-instruct", "OLMoE-1B-7B-0924-Instruct", "OLMoE-1B-7B-Instruct"),
          ("qwen1.5-moe", "Qwen1.5-MoE-A2.7B-Chat", "Qwen1.5-MoE-A2.7B-Chat"),
          ("dsv2-lite-chat", "DeepSeek-V2-Lite-Chat", "DeepSeek-V2-Lite-Chat")]
TAG, SET = "a6000_r250", "promoe"
LRU = "cache only (LRU)"
# (label, colour, prefix of the configuration name in the result file)
ROWS = [("fetch k at d=1", BLUE, "ours: fetch k at d=1"),
        ("fetch k at d=1 and 8", BLUE, "ours: fetch k at d=1 and 8"),
        ("k at d=1; d=8 only protects", ORANGE, "ours: k at d=1; d=8 protects only"),
        ("k at d=1; d=8 and 16 only protect", ORANGE, "ours: k at d=1; d=8 and 16 protect only"),
        ("tapered fetch, rest protected", ORANGE, "ours: tapered"),
        ("perfect predictor: k at d=1", GREY, "perfect: k at d=1"),
        ("perfect predictor: k at d=1 and 8", GREY, "perfect: k at d=1 and 8")]
# (model, configuration, repeat) of suite av, timed while other jobs loaded the machine's CPUs
EXCLUDE = {("DeepSeek-V2-Lite-Chat", "perfect: k at d=1", 2), ("DeepSeek-V2-Lite-Chat", "perfect: k at d=1 and 8", 2)}
# (suite, model, repeat): whole repeats timed under such load. In av2 on DeepSeek-V2-Lite-Chat, repeat 1 of its last
# configuration (fetch k at d=1 and 2) was also hit; no figure uses that configuration.
EXCLUDE_REPEATS = {("av3", "Qwen1.5-MoE-A2.7B-Chat", 1)}
# (key in the score files, label, colour, line style, marker)
CURVES = [("tables", "vote tables + heuristic (ours)", BLUE, "-", "o"),
          ("tables_only", "vote tables alone (ours)", BLUE, (0, (4, 2)), "o"),
          ("gate", "heuristic (Fate, HOBBIT)", ORANGE, "-", "s"),
          ("mlp", "MLP (ProMoE)", AQUA, "-", "^")]
LEADS = (1, 2, 4, 8, 16)                    # leads shown on the E1 curves


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK, "pdf.fonttype": 42})


def clean(ax):
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(axis="both", length=0)


def save(fig, name):
    for ext in ("pdf", "png"): fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("wrote", os.path.join("docs", "figures", name + ".{pdf,png}"))


# ---- avenues: gain over the LRU cache
def speed(rep): return sum(p["n_decode"] for p in rep["prompts"]) / sum(p["decode_s"] for p in rep["prompts"])


def gains(short):
    out = []
    for lab, col, key in ROWS:
        suite = "av"                                # a key "av2:<name>" takes the row, and its LRU baseline, from the av2 run
        if key[:4] in ("av2:", "av3:", "av4:"): suite, key = key[:3], key[4:]
        path = os.path.join(RES, f"run_{short}__{SET}__{suite}_{TAG}.json")
        if not os.path.exists(path): out.append(None); print(f"  {short:28s} {lab:40s} not measured yet"); continue
        res = json.load(open(path))["results"]
        kept = lambda name: [speed(r) for i, r in enumerate(res[name]["repeats"])
                             if (short, name, i) not in (EXCLUDE if suite == "av" else ()) and (suite, short, i) not in EXCLUDE_REPEATS]
        lru = kept(LRU); base = sum(lru) / len(lru)
        pre, suf = key.split("*") if "*" in key else (key, "")      # "a*b": the name starts with a and ends with b
        name = key if key in res else next(n for n in res if n.startswith(pre) and n.endswith(suf))
        v = kept(name); out.append(100 * (sum(v) / len(v) / base - 1))
        print(f"  {short:28s} {lab:40s} {out[-1]:+6.1f} %  ({len(v)} repeats, {sum(v) / len(v):.2f} tok/s; LRU {base:.2f})")
    return out


def avenues(name=None, height=4.3, cuts=(4.5, 1.5), top=0.94, legend_y=0.925, labels=None):
    fig, axes = plt.subplots(1, len(MODELS), figsize=(12.4 if len(MODELS) == 3 else 4.0 * len(MODELS), height), sharey=True, sharex=True)
    ys = list(range(len(ROWS)))[::-1]
    for ax, (_, short, title) in zip(axes, MODELS):
        vals = gains(short)
        got = [(y, v, c) for y, v, (_, c, _) in zip(ys, vals, ROWS) if v is not None]
        ax.barh([y for y, _, _ in got], [v for _, v, _ in got], height=0.58, color=[c for _, _, c in got], linewidth=0, zorder=3)
        for y, v, _ in got: ax.text(v + 0.7, y, f"+{v:.1f}%", va="center", ha="left", fontsize=10, color=INK, zorder=4)
        ax.set_title(title, fontsize=11.5, loc="left", pad=8, color=INK, fontweight="bold")
        ax.set_xlim(0, 46); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xticklabels(["0", "10%", "20%", "30%", "40%"])
        ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0); clean(ax)
        for cut in cuts: ax.axhline(cut, color=GRID, linewidth=0.8, zorder=1)
    axes[0].set_yticks(ys); axes[0].set_yticklabels([lab for lab, _, _ in ROWS], fontsize=10.5)
    labels = labels or ("fetch k at every lead used", "long lead only protects, or fetches fewer" if len(ROWS) > 4 else "long lead only protects", "perfect predictor")
    fig.legend(handles=[Patch(color=BLUE, label=labels[0]), Patch(color=ORANGE, label=labels[1]), Patch(color=GREY, label=labels[2])],
               loc="upper left", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.005, legend_y), handlelength=1.1, handleheight=1.0, columnspacing=1.8)
    fig.suptitle("Decode speed gained over the LRU cache alone, 25% of the experts on the GPU", x=0.008, ha="left", fontsize=13.5, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, top), w_pad=1.6)
    save(fig, name or f"avenues_{TAG}")


# ---- E1: prediction accuracy against lead
def scores(short):
    """predictor -> [(d, accuracy over all layers)] on the promoe set, leads the predictor covers only (as eval/e1_table.py)."""
    sc = {nm: v for nm, v in json.load(open(os.path.join(RES, f"fast_{short}__{SET}_warm.json")))["scores"].items()}
    p = os.path.join(RES, f"baselines_{short}.json")
    if os.path.exists(p): sc.update(json.load(open(p))["scores"].get(SET, {}))
    return {nm: sorted((int(d), x["all"]["acc_k"]) for d, x in v.items() if x["all"]["coverage"] > 0 and int(d) in LEADS) for nm, v in sc.items()}


def e1_panel(ax, short, title):
    sc = scores(short)
    for nm, lab, col, ls, mk in CURVES:
        pts = sc.get(nm)
        if not pts: continue
        ax.plot([d for d, _ in pts], [a for _, a in pts], linestyle=ls, color=col, linewidth=2, marker=mk, markersize=7.5,
                markeredgecolor="white", markeredgewidth=1.3, solid_capstyle="round", zorder=4 if nm == "tables" else 3, clip_on=False)
        print(f"  {short:28s} {lab:42s} " + " ".join(f"d={d}:{a:.3f}" for d, a in pts))
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels(["1", "2", "4", "8", "16"]); ax.minorticks_off()
    ax.set_xlim(0.88, 18.2); ax.set_ylim(0, 1); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0); clean(ax)
    ax.set_title(title, fontsize=11.5, loc="left", pad=8, color=INK, fontweight="bold")
    ax.set_xlabel("lead d (layers ahead)")


def e1_handles():
    return [Line2D([], [], color=col, linestyle=ls, linewidth=2, marker=mk, markersize=7.5, markeredgecolor="white", markeredgewidth=1.3, label=lab)
            for _, lab, col, ls, mk in CURVES]


def e1():
    fig, axes = plt.subplots(1, len(MODELS), figsize=(12.4, 4.6), sharey=True)
    for ax, (_, short, title) in zip(axes, MODELS): e1_panel(ax, short, title)
    axes[0].set_ylabel("expert prediction accuracy")
    fig.legend(handles=e1_handles(), loc="upper left", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.005, 0.925), handlelength=2.6, columnspacing=1.8)
    fig.suptitle("Prediction accuracy against lead", x=0.008, ha="left", fontsize=13.5, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.6)
    save(fig, "e1_a6000")
    for key, short, title in MODELS:
        fig, ax = plt.subplots(figsize=(6.6, 5.2))
        e1_panel(ax, short, title); ax.set_ylabel("expert prediction accuracy")
        fig.legend(handles=e1_handles(), loc="upper left", ncol=2, frameon=False, fontsize=8.8, bbox_to_anchor=(0.01, 0.995), handlelength=2.6, columnspacing=1.4)
        fig.tight_layout(rect=(0, 0, 1, 0.9)); save(fig, f"e1_a6000_{key}")


# ---- cache-rate sweep: gain over the LRU cache against the share of experts on the GPU
RATES = [("a6000_r125", "12.5%"), ("a6000_r250", "25%"), ("a6000_r500", "50%")]
# (label, colour, line style, marker, prefix of the configuration name)
SWEEP = [("fetch k at d=1", BLUE, "-", "o", "ours: fetch k at d=1"),
         ("fetch k at d=1 and 8", BLUE, (0, (4, 2)), "o", "ours: fetch k at d=1 and 8"),
         ("k at d=1; d=8 and 16 only protect", ORANGE, "-", "s", "ours: k at d=1; d=8 and 16 protect only"),
         ("perfect predictor: k at d=1 and 8", GREY, "-", "D", "perfect: k at d=1 and 8")]


def gain_at(short, tag, key):
    path = os.path.join(RES, f"run_{short}__{SET}__av_{tag}.json")
    if not os.path.exists(path): return None
    res = json.load(open(path))["results"]
    kept = lambda name: [speed(r) for i, r in enumerate(res[name]["repeats"]) if tag != TAG or (short, name, i) not in EXCLUDE]
    name = key if key in res else next(n for n in res if n.startswith(key))
    lru, v = kept(LRU), kept(name)
    return 100 * ((sum(v) / len(v)) / (sum(lru) / len(lru)) - 1)


def sweep():
    fig, axes = plt.subplots(1, len(MODELS), figsize=(12.4, 4.6), sharey=True)
    xs = list(range(len(RATES)))
    for ax, (_, short, title) in zip(axes, MODELS):
        for lab, col, ls, mk, key in SWEEP:
            pts = [(x, gain_at(short, tag, key)) for x, (tag, _) in zip(xs, RATES)]
            pts = [(x, g) for x, g in pts if g is not None]
            ax.plot([x for x, _ in pts], [g for _, g in pts], linestyle=ls, color=col, linewidth=2, marker=mk, markersize=7.5,
                    markeredgecolor="white", markeredgewidth=1.3, solid_capstyle="round", zorder=3, clip_on=False)
            print(f"  {short:28s} {lab:36s} " + " ".join(f"{RATES[x][1]}:{g:+.1f}%" for x, g in pts))
        ax.set_xticks(xs); ax.set_xticklabels([lab for _, lab in RATES]); ax.set_xlim(-0.25, len(RATES) - 0.75)
        ax.set_ylim(-6, 57); ax.set_yticks([0, 10, 20, 30, 40, 50]); ax.set_yticklabels(["0", "10%", "20%", "30%", "40%", "50%"])
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0); clean(ax)
        ax.axhline(0, color="#b0b0b0", linewidth=1.0, zorder=1); ax.spines["bottom"].set_visible(False)
        ax.set_title(title, fontsize=11.5, loc="left", pad=8, color=INK, fontweight="bold")
        ax.set_xlabel("share of the experts on the GPU")
    axes[0].set_ylabel("decode speed gained over LRU")
    fig.legend(handles=[Line2D([], [], color=col, linestyle=ls, linewidth=2, marker=mk, markersize=7.5, markeredgecolor="white", markeredgewidth=1.3, label=lab)
                        for lab, col, ls, mk, _ in SWEEP],
               loc="upper left", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.005, 0.925), handlelength=2.6, columnspacing=1.8)
    fig.suptitle("Decode speed gained over the LRU cache alone, by cache size", x=0.008, ha="left", fontsize=13.5, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.6)
    save(fig, "sweep_a6000")


if __name__ == "__main__":
    import sys
    style(); os.makedirs(FIG, exist_ok=True)
    if "sweep" in sys.argv[1:]: sweep()
    elif "four" in sys.argv[1:]:        # the speed figure with Qwen3-30B as a fourth panel, written to its own file
        MODELS.append(("qwen3-30b", "Qwen3-30B-A3B-Instruct-2507", "Qwen3-30B-A3B-Instruct"))
        avenues(f"avenues_{TAG}_4models")
    elif "story" in sys.argv[1:]:       # four bars; the protect bar is the av2 run that protects at every longer lead
        ROWS[:] = [ROWS[0], ROWS[1], ("k at d=1; every longer lead only protects", ORANGE, "av2:ours: k at d=1; d=2, 4, 8 and 16 protect only"), ROWS[6]]
        avenues(f"avenues_{TAG}_story", height=3.7, cuts=(0.5,), top=0.915, legend_y=0.905)
    elif "no16" in sys.argv[1:]:        # no lead-16 predictions: tapered fetch with and without protection (av3), protection at 2, 4, 8 (av4)
        ROWS[:] = [ROWS[0], ROWS[1], ("tapered fetch at d=1, 2, 4, 8", BLUE, "av3:ours: tapered*no protection"),
                   ("tapered fetch, rest protected", ORANGE, "av3:ours: tapered*rest of k protected"),
                   ("k at d=1; d=2, 4, 8 only protect", ORANGE, "av4:ours: k at d=1; d=2, 4 and 8 protect only"), ROWS[6]]
        avenues(f"avenues_{TAG}_no16", height=4.3, cuts=(0.5,), top=0.93, legend_y=0.92, labels=("fetch only", "fetch plus protection", "perfect predictor"))
    elif "short" in sys.argv[1:]:       # the four bars that carry the argument, written to its own file
        ROWS[:] = [ROWS[0], ROWS[1], ROWS[3], ROWS[6]]
        avenues(f"avenues_{TAG}_short", height=3.1, cuts=(0.5,), top=0.90, legend_y=0.895)
    else: avenues(); e1()
