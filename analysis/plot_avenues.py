"""Figure for the exploratory replay in analysis/avenues.py: gain over LRU of each way of using the predictions,
one panel per model. Reads <results>/avenues/*.json, writes docs/figures/avenues.{pdf,png}.

  python analysis/plot_avenues.py
  python analysis/plot_avenues.py --real [--tag h100_r250] [--set promoe]     measured runs of suite "av" (runtime/run.py):
      reads <results>/run_*__<set>__av_<tag>.json, writes docs/figures/avenues_real_<tag>.{pdf,png}
"""
import glob, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "eval"))
import protocol  # noqa: E402
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#a8a8a8"          # as tested / new use of the far prediction / perfect predictor (reference)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PANELS = [("DeepSeek-V2-Lite__dev-gsm8k", "DeepSeek-V2-Lite", "development"), ("OLMoE-1B-7B-0924__dev-gsm8k", "OLMoE, 25% cache", "development"),
          ("deepseek-moe-16b-chat__promoe", "DeepSeekMoE-16B", "held out"), ("Qwen1.5-MoE-A2.7B-Chat__promoe", "Qwen1.5-MoE", "held out"),
          ("DeepSeek-V2-Lite-Chat__promoe", "DeepSeek-V2-Lite-Chat", "held out"),
          ("Mixtral-8x7B-Instruct-v0.1__hobbit", "Mixtral-8x7B", "held out")]
PANELS = [p for p in PANELS if os.path.exists(os.path.join(protocol.RESULTS, "avenues", p[0] + ".json"))]
# (label, colour, how to find the row: exact name or prefix)
LARGE = "--large-tables" in sys.argv        # overlay the 2^20-row-table results as diamonds
ROWS = [("gate: fetch k at d=1", BLUE, "gate: fetch k at d=1"),
        ("ours: fetch k at d=1", BLUE, "ours: fetch k at d=1"),
        ("ours: fetch k at d=1 and 2", BLUE, "ours: k at d=1 and 2"),
        ("ours: fetch k at d=1 and 4", BLUE, "ours: k at d=1 and 4"),
        ("ours: fetch k at d=1 and 8 (frozen design)", BLUE, "ours: fetch k at d=1 and 8"),
        ("ours: k at d=1, only top k/2 at d=2", ORANGE, "ours: k at d=1, top %H at d=2"),
        ("ours: k at d=1, only top 2 at d=8", ORANGE, "ours: k at d=1, top 2 at d=8"),
        ("ours: k at d=1; d=4 only protects", ORANGE, "ours: k at d=1; d=4 protects only (k)"),
        ("ours: k at d=1; d=8 only protects", ORANGE, "ours: k at d=1; d=8 protects only (k)"),
        ("ours: k at d=1; d=2, 4 and 8 only protect", ORANGE, "ours: k at d=1; d=2,4,8 protect only"),
        ("ours: k at d=1; d=8 and 16 only protect", ORANGE, "ours: k at d=1; d=8 and 16 protect only"),
        ("ours: tapered fetch at d=1/2/4/8, rest protected", ORANGE, "ours: tapered"),
        ("perfect: k at d=1", GREY, "perfect: k at d=1"),
        ("perfect: k at d=1 and 8", GREY, "perfect: k at d=1 and 8")]
NB, NO = 5, 7                                                    # rows in the blue and orange groups


def pick(rows, key):
    if "%H" in key: return next(r for r in rows if r["name"].startswith("ours: k at d=1, top ") and r["name"].endswith(" at d=2"))
    exact = [r for r in rows if r["name"] == key]
    if exact: return exact[0]
    c = [r for r in rows if r["name"].startswith(key)]
    if key == "ours: tapered": c = [r for r in c if "protected" in r["name"]]
    return c[0]


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(2.7 * len(PANELS), 5.2), sharey=True, sharex=True)
    ys = list(range(len(ROWS)))[::-1]
    for ax, (f, title, role) in zip(axes, PANELS):
        j = json.load(open(os.path.join(protocol.RESULTS, "avenues", f + ".json")))
        lru = j["rows"][0]["tok_s"]
        vals = [100 * (pick(j["rows"], key)["tok_s"] / lru - 1) for _, _, key in ROWS]
        ax.barh(ys, vals, height=0.56, color=[c for _, c, _ in ROWS], linewidth=0, zorder=3)
        big = os.path.join(protocol.RESULTS, "avenues", f + "__r20.json")          # the same replay with 2^20-row tables
        v20 = [None] * len(ROWS)
        if LARGE and os.path.exists(big):
            jb = json.load(open(big)); lb = jb["rows"][0]["tok_s"]
            v20 = [100 * (pick(jb["rows"], key)["tok_s"] / lb - 1) if lab.startswith("ours") else None for lab, _, key in ROWS]
            pts = [(v, y) for v, y in zip(v20, ys) if v is not None]
            ax.scatter([v for v, _ in pts], [y for _, y in pts], marker="D", s=26, color=INK, edgecolor="white", linewidth=1.0, zorder=5)
        for y, v, vb in zip(ys, vals, v20): ax.text(max(v, vb or 0, 0) + (1.5 if LARGE else 0.9), y, f"{v:+.1f}", va="center", ha="left", fontsize=8, color=INK, zorder=4)
        ax.set_title(f"{title}\n", fontsize=9.5, loc="left", pad=2, color=INK)
        ax.text(0, 1.02, role, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
        ax.set_xlim(0, 58); ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID); ax.tick_params(axis="both", length=0)
        ax.axhline(len(ROWS) - NB - 0.5, color=GRID, linewidth=0.8); ax.axhline(len(ROWS) - NB - NO - 0.5, color=GRID, linewidth=0.8)
    axes[0].set_yticks(ys); axes[0].set_yticklabels([lab for lab, _, _ in ROWS])
    fig.supxlabel("decode speed over the LRU cache alone (%), replay, predictor cost not charged", fontsize=8.5, color=INK2, y=0.07)
    fig.legend(handles=[Patch(color=BLUE, label="fetch k at every lead used (the study's rule)"), Patch(color=ORANGE, label="new: fewer fetches at longer lead, or protection only (exploratory)"),
                        Patch(color=GREY, label="perfect predictor, for reference"),
                        ] + ([Line2D([], [], marker="D", linestyle="", color=INK, markeredgecolor="white", markersize=6, label="same variant with 2$^{20}$-row tables (136 MB per lead instead of 1.1 MB)")] if LARGE else []),
               loc="lower center", ncol=2 if LARGE else 3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.075 if LARGE else -0.035))
    fig.suptitle("Protecting cached experts and fetching fewer at long lead beat fetching k at d=8" + ("; much larger tables add at most a point" if LARGE else ""), x=0.008, ha="left", fontsize=11, color=INK, y=1.0)
    fig.tight_layout(rect=(0, 0.055, 1, 0.975), w_pad=1.2)
    for ext in ("pdf", "png"): fig.savefig(os.path.join(ROOT, "docs", "figures", f"avenues.{ext}"), dpi=170, bbox_inches="tight", facecolor="white")


# ---- measured runs of suite "av" (eval/configs.py): (label, colour, prefix of the configuration name)
REAL_ROWS = [("ours: fetch k at d=1", BLUE, "ours: fetch k at d=1"),
             ("ours: fetch k at d=1 and 8 (frozen design)", BLUE, "ours: fetch k at d=1 and 8"),
             ("ours: k at d=1; d=8 only protects", ORANGE, "ours: k at d=1; d=8 protects only"),
             ("ours: k at d=1; d=8 and 16 only protect", ORANGE, "ours: k at d=1; d=8 and 16 protect only"),
             ("ours: tapered fetch at d=1/2/4/8, rest protected", ORANGE, "ours: tapered"),
             ("perfect: k at d=1", GREY, "perfect: k at d=1"),
             ("perfect: k at d=1 and 8", GREY, "perfect: k at d=1 and 8")]
REAL_ORDER = ["OLMoE-1B-7B-0924-Instruct", "Qwen1.5-MoE-A2.7B-Chat", "DeepSeek-V2-Lite-Chat", "Qwen3-30B-A3B-Instruct-2507"]
LRU = "cache only (LRU)"


def real(tag, set_name):
    """Gain in measured decode speed over the LRU cache alone, per configuration: bar = mean of the repeats, line = their range."""
    speed = lambda rep: sum(p["n_decode"] for p in rep["prompts"]) / sum(p["decode_s"] for p in rep["prompts"])
    files = glob.glob(os.path.join(protocol.RESULTS, f"run_*__{set_name}__av_{tag}.json"))
    short = lambda f: os.path.basename(f)[4:].split("__")[0]
    files.sort(key=lambda f: (REAL_ORDER.index(short(f)) if short(f) in REAL_ORDER else len(REAL_ORDER), short(f)))
    runs = [(short(f), json.load(open(f))) for f in files]
    runs = [(s, j) for s, j in runs if LRU in j["results"]]
    if not runs: sys.exit(f"no run_*__{set_name}__av_{tag}.json with an LRU row in {protocol.RESULTS}")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
    fig, axes = plt.subplots(1, len(runs), figsize=(4.3 + 2.4 * len(runs), 3.3), sharey=True, squeeze=False); axes = axes[0]
    ys = list(range(len(REAL_ROWS)))[::-1]
    for ax, (s, j) in zip(axes, runs):
        res = j["results"]; base = [speed(r) for r in res[LRU]["repeats"]]; lru = sum(base) / len(base)
        ok = all(p["same_as_first_config"] and not p["mismatch"] for c in res.values() for r in c["repeats"] for p in r["prompts"])
        print(f"{s}: LRU {lru:.2f} tok/s (repeats {min(base):.2f} to {max(base):.2f}), {len(base)} repeats, {len(res[LRU]['repeats'][0]['prompts'])} prompts, "
              f"outputs identical to the trace in every configuration: {ok}")
        lo = hi = 0.0
        for y, (lab, col, key) in zip(ys, REAL_ROWS):
            name = key if key in res else next((n for n in res if n.startswith(key)), None)
            if name is None or not res[name]["repeats"]:
                ax.text(0, y, " not run", va="center", ha="left", fontsize=8, color=INK2); print(f"  {lab:50s} not run"); continue
            g = [100 * (speed(r) / lru - 1) for r in res[name]["repeats"]]; v = sum(g) / len(g)
            ax.barh(y, v, height=0.56, color=col, linewidth=0, zorder=3)
            if len(g) > 1: ax.plot([min(g), max(g)], [y, y], color=INK, linewidth=1.1, solid_capstyle="butt", zorder=4)
            e = max(g) if v >= 0 else min(g)
            ax.annotate(f"{v:+.1f}", (e, y), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points", va="center", ha="left" if v >= 0 else "right", fontsize=8, color=INK, zorder=5)
            lo, hi = min(lo, *g), max(hi, *g)
            print(f"  {lab:50s} {v:+6.1f} %   repeats " + " ".join(f"{x:+.1f}" for x in g))
        a = j["args"]; span = max(hi - lo, 1.0)
        mem = f"{a['rate']:.0%} of experts on the GPU" if a.get("rate") is not None else f"{a['gb']:g} GB GPU budget" if a.get("gb") is not None else "all experts on the GPU"
        ax.set_title(f"{s}\n", fontsize=9.5, loc="left", pad=2, color=INK)
        ax.text(0, 1.02, f"{mem}; LRU {lru:.1f} tok/s" + ("" if ok else "; OUTPUT CHECK FAILED"), transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
        ax.set_xlim(lo - (0.2 * span if lo < 0 else 0), hi + 0.2 * span)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0); ax.set_axisbelow(True)
        ax.axvline(0, color=INK2, linewidth=0.8, zorder=2)
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID); ax.tick_params(axis="both", length=0)
        ax.axhline(4.5, color=GRID, linewidth=0.8); ax.axhline(1.5, color=GRID, linewidth=0.8)
    axes[0].set_yticks(ys); axes[0].set_yticklabels([lab for lab, _, _ in REAL_ROWS])
    j = runs[0][1]; nrep = len(j["results"][LRU]["repeats"]); npr = len(j["results"][LRU]["repeats"][0]["prompts"])
    fig.supxlabel(f"measured decode speed over the LRU cache alone (%), {j['env']['gpu']}, {npr} prompts; bar = mean of {nrep} repeat{'s' * (nrep > 1)}"
                  + (", line = range of the repeats" if nrep > 1 else ""), fontsize=8.5, color=INK2, y=0.1)
    fig.legend(handles=[Patch(color=BLUE, label="fetch k at every lead used (the study's rule)"), Patch(color=ORANGE, label="fewer fetches at longer lead, or protection only"),
                        Patch(color=GREY, label="perfect predictor, for reference")], loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.045))
    fig.suptitle("Measured on the GPU: gain over the LRU cache for each way of using the predictions", x=0.008, ha="left", fontsize=11, color=INK, y=1.0)
    fig.tight_layout(rect=(0, 0.075, 1, 0.97), w_pad=1.2)
    for ext in ("pdf", "png"): fig.savefig(os.path.join(ROOT, "docs", "figures", f"avenues_real_{tag}.{ext}"), dpi=170, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    opt = lambda flag, default: sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default
    if "--real" in sys.argv: real(opt("--tag", "h100_r250"), opt("--set", "promoe"))
    else: main()
