"""Paper figures from the measured runs on the RTX A6000 server (results/a6000), sized for a two-column page (6.75 in).

  python analysis/plot_paper.py            writes docs/figures/paper_accuracy.pdf, paper_speed.pdf, paper_sweep.pdf and paper_pipeline.pdf (and .png)
  python analysis/plot_paper.py numbers    also prints the numbers the Results section quotes

No titles inside the figures; the captions carry them. Every speedup is relative to the LRU baseline of the same run.
MOE_BP_RESULTS selects the directory with the result files (default results/a6000).
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, os.environ.get("MOE_BP_RESULTS", "results/a6000"))
FIG = os.path.join(ROOT, "docs", "figures")
MODELS = [("OLMoE-1B-7B-0924-Instruct", "OLMoE-1B-7B"), ("Qwen1.5-MoE-A2.7B-Chat", "Qwen1.5-MoE-A2.7B"), ("DeepSeek-V2-Lite-Chat", "DeepSeek-V2-Lite")]
TAG, SET, WIDTH = "a6000_r250", "promoe", 6.75
LEADS = (1, 2, 4, 8)                # leads on the accuracy figure
# bars of the speed figure: (label, suite, configuration name or "start*end")
ROWS = [("Fate", "prior", "fate"),
        ("HOBBIT", "prior", "hobbit"),
        ("ProMoE", "prior", "promoe"),
        ("fetch $k$ at $d$=1", "leads", "ours: fetch k at d=1"),
        ("fetch $k$ at $d$=1 and 8", "leads", "ours: fetch k at d=1 and 8"),
        ("tapered fetch at $d$=1, 2, 4, 8", "tapered", "ours: tapered*no protection"),
        ("tapered fetch, rest protected", "tapered", "ours: tapered*rest of k protected"),
        ("$k$ at $d$=1; $d$=2, 4, 8 only protect", "protect", "ours: k at d=1; d=2, 4 and 8 protect only (k)"),
        ("perfect predictor: $k$ at $d$=1 and 8", "leads", "perfect: k at d=1 and 8")]
D1, D18, TAPER, TAPER_P, P248, PERFECT = (r[2] for r in ROWS[3:])     # configuration names, for numbers()
TTFT = lambda rep: 1000 * sum(p["ttft"] for p in rep["prompts"]) / len(rep["prompts"])
_cache = {}


def run(short, suite, tag=TAG):
    key = (short, suite, tag)
    if key not in _cache: _cache[key] = json.load(open(os.path.join(RES, f"run_{short}__{SET}__{suite}_{tag}.json")))["results"]
    return _cache[key]


def kept(short, suite, name, tag=TAG):
    """The repeats of one configuration (the paper's runs time each configuration once)."""
    res = run(short, suite, tag)
    if name not in res:
        pre, suf = name.split("*") if "*" in name else (name, "")
        name = next(n for n in res if n.startswith(pre) and n.endswith(suf))
    return res[name]["repeats"]


def speed(rep): return sum(p["n_decode"] for p in rep["prompts"]) / sum(p["decode_s"] for p in rep["prompts"])     # decode tokens per second
def lru_name(short, suite, tag=TAG): return next(n for n in run(short, suite, tag) if n in ("cache only (LRU)", "lru"))
def mean(v): return sum(v) / len(v)
def tok_s(short, suite, name, tag=TAG): return mean([speed(r) for r in kept(short, suite, name, tag)])
def speedup(short, suite, name, tag=TAG): return 100 * (tok_s(short, suite, name, tag) / tok_s(short, suite, lru_name(short, suite, tag), tag) - 1)


def scores(short, part="all"):
    """predictor -> [(d, accuracy)] on decode tokens. part "all": every layer, a layer without a prediction counts as a miss;
    "late": only the layers T >= d; "early": only the layers T < d, which are predicted across a token boundary. The result files
    hold "late" and "early" at lead 8 only, the lead the paper quotes them for.
    "tables" is our predictor and "tables_only" its vote tables without the heuristic (predictors/fast.py). "gate" (the heuristic of
    Fate and HOBBIT) and "mlp" (ProMoE's MLP, trained for leads 1, 2, 4 and 8) are the versions extended across token boundaries
    (baselines/cross_token.py): for T < d they predict from the previous token's layer L+T-d."""
    sc = dict(json.load(open(os.path.join(RES, f"fast_{short}__{SET}_warm.json")))["scores"])
    for x in sc["tables"].values():       # predictors/fast.py scores "all" and "late" layers; the layers T < d are the lookups in "all" that are not in "late"
        if "late" in x:
            a, l = x["all"], x["late"]
            x["early"] = dict(n=a["n"] - l["n"], acc_k=(a["acc_k"] * a["n"] - l["acc_k"] * l["n"]) / (a["n"] - l["n"]))
    xt = json.load(open(os.path.join(RES, f"baselines_{short}_xt.json")))["scores"]
    sc["gate"], sc["mlp"] = xt["gate_xt"], xt["mlp_xt"]
    return {nm: sorted((int(d), x[part]["acc_k"]) for d, x in v.items() if int(d) in LEADS and part in x) for nm, v in sc.items()}


# Look of the figures: Times-like text, a closed black frame
# with ticks pointing inwards on all four sides, hollow markers, bars with a thin black outline and hatching, few colours.
C_OURS, C_HEUR, C_MLP = "#1f4e9c", "#c8501e", "#2a8c5a"
# (score name, legend label, colour, line style, marker, filled)
SERIES = [("tables", "Vote tables + heuristic (ours)", C_OURS, "-", "o", True), ("tables_only", "Vote tables alone", C_OURS, (0, (4, 2)), "o", False),
          ("gate", "Heuristic (Fate, HOBBIT)", C_HEUR, "-", "s", False), ("mlp", "MLP (ProMoE)", C_MLP, "-", "^", False)]
# bars of the speed figure, in the order of ROWS: (legend label, face colour, hatch, hatch colour). Neighbouring bars
# differ in lightness as well as in hue. Fate and HOBBIT in the accuracy figure's heuristic orange (HOBBIT a darker shade),
# ProMoE in its MLP green; ours in blue, fetch only = blue hatching on white,
# fetch and protect = solid; the perfect predictor in grey.
BARS = [("Fate", C_HEUR, None, None), ("HOBBIT", "#8a3210", None, None), ("ProMoE", C_MLP, None, None),
        ("Ours: fetch $k$ at $d$=1", "white", "//////", C_OURS), ("Ours: fetch $k$ at $d$=1 and 8", "white", "\\\\\\\\\\\\", C_OURS),
        ("Ours: tapered fetch at $d$=1, 2, 4, 8", "white", "xxxxx", C_OURS), ("Ours: tapered fetch, rest protected", "#6f9fe0", None, None),
        ("Ours: fetch $k$ at $d$=1; protect at $d$=2, 4, 8", "#12305f", None, None), ("Perfect predictor: $k$ at $d$=1 and 8", "#cfcfcf", None, None)]


def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.6, "text.color": "black",
                         "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black", "axes.linewidth": 0.6,
                         "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.7, "legend.handletextpad": 0.5})


def save(fig, name, tight=True):
    kw = dict(bbox_inches="tight", pad_inches=0.02) if tight else {}
    for ext in ("pdf", "png"): fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, facecolor="white", **kw)
    plt.close(fig); print("wrote", os.path.join("docs", "figures", name + ".{pdf,png}"))


def accuracy():
    from matplotlib.ticker import MultipleLocator
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.95), sharey=True)
    line = lambda col, ls, mk, filled: dict(color=col, linestyle=ls, linewidth=1.1, marker=mk, markersize=4.6, markerfacecolor=col if filled else "white", markeredgecolor=col,
                                            markeredgewidth=0.9)
    for ax, (short, title) in zip(axes, MODELS):
        sc = scores(short)
        for nm, _, col, ls, mk, filled in SERIES:
            pts = sc.get(nm)
            if pts: ax.plot([d for d, _ in pts], [100 * a for _, a in pts], zorder=4 if nm == "tables" else 3, **line(col, ls, mk, filled))
        ax.set_xscale("log", base=2); ax.set_xticks(list(LEADS)); ax.set_xticklabels([str(d) for d in LEADS]); ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlim(0.84, 9.5); ax.set_ylim(30, 90); ax.yaxis.set_major_locator(MultipleLocator(20)); ax.yaxis.set_minor_locator(MultipleLocator(5))
        ax.set_title(title, fontsize=8.5, pad=3); ax.set_xlabel("Lead $d$ (layers ahead)", labelpad=1.5)
    axes[0].set_ylabel("Prediction accuracy (%)")
    fig.legend(handles=[Line2D([], [], label=lab, **line(col, ls, mk, filled)) for _, lab, col, ls, mk, filled in SERIES], loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=1.8, labelspacing=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.9)
    save(fig, "paper_accuracy")


def speed_bars():
    """One panel, one group of bars per model, as in the speed figures of the papers we compare with."""
    from matplotlib.ticker import MultipleLocator
    fig, ax = plt.subplots(figsize=(WIDTH, 2.55))
    n = len(ROWS); w = 0.092
    for g, (short, title) in enumerate(MODELS):
        for i, ((_, suite, name), (_, fc, hatch, hc)) in enumerate(zip(ROWS, BARS)):
            v = speedup(short, suite, name); x = g + (i - (n - 1) / 2) * w
            if hatch: ax.bar(x, v, width=w, facecolor=fc, edgecolor=hc, linewidth=0, hatch=hatch, zorder=3)     # coloured hatching, then the outline
            ax.bar(x, v, width=w, facecolor="none" if hatch else fc, edgecolor="#1a1a1a", linewidth=0.5, zorder=3)
            ax.text(x, v + 0.8, f"{v:.1f}", rotation=90, va="bottom", ha="center", fontsize=6.4, zorder=4)
    ax.set_xticks(range(len(MODELS))); ax.set_xticklabels([t for _, t in MODELS], fontsize=8.5); ax.tick_params(axis="x", which="both", length=0)
    ax.set_xlim(-0.5, len(MODELS) - 0.5); ax.set_ylim(0, 47); ax.yaxis.set_major_locator(MultipleLocator(10)); ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.set_axisbelow(True); ax.yaxis.grid(True, which="major", color="#bdbdbd", linewidth=0.4, linestyle=(0, (3, 3)))
    ax.set_ylabel("Decode speedup over LRU (%)")
    outline = lambda: Patch(facecolor="none", edgecolor="#1a1a1a", linewidth=0.5)
    fig.legend(handles=[(Patch(facecolor=fc, edgecolor=hc, linewidth=0, hatch=hatch), outline()) if hatch else Patch(facecolor=fc, edgecolor="#1a1a1a", linewidth=0.5)
                        for _, fc, hatch, hc in BARS], labels=[b[0] for b in BARS], loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.7, handleheight=0.85, columnspacing=1.6, labelspacing=0.35)
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    save(fig, "paper_speed")


# the cache-size table as a figure: (legend label, configuration in suite leads, face colour, hatch, hatch colour). Bars that also appear in the
# speed figure keep their look; protection at lead 8 only is a configuration of its own and gets its own blue.
SWEEP = [("Ours: fetch $k$ at $d$=1", "ours: fetch k at d=1", "white", "//////", C_OURS),
         ("Ours: fetch $k$ at $d$=1 and 8", "ours: fetch k at d=1 and 8", "white", "\\\\\\\\\\\\", C_OURS),
         ("Ours: tapered fetch, rest protected", "ours: tapered*rest of k protected", "#6f9fe0", None, None),
         ("Ours: fetch $k$ at $d$=1; protect at $d$=8", "ours: k at d=1; d=8 protects only (k)", C_OURS, None, None),
         ("Perfect predictor: $k$ at $d$=1 and 8", "perfect: k at d=1 and 8", "#cfcfcf", None, None)]
SWEEP_TAGS = [("12.5%", "a6000_r125"), ("25%", "a6000_r250"), ("50%", "a6000_r500")]


def sweep_bars():
    """Decode speedup over LRU at the three cache sizes (the cache-size table), one panel per model, one group of bars per cache size.
    Speedups only; the LRU speeds of the table's first row are not shown."""
    from matplotlib.ticker import MultipleLocator
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.4), sharey=True)
    n = len(SWEEP); w = 0.165
    for ax, (short, title) in zip(axes, MODELS):
        for g, (_, tag) in enumerate(SWEEP_TAGS):
            for i, (_, name, fc, hatch, hc) in enumerate(SWEEP):
                v = speedup(short, "leads", name, tag); x = g + (i - (n - 1) / 2) * w
                if hatch: ax.bar(x, v, width=w, facecolor=fc, edgecolor=hc, linewidth=0, hatch=hatch, zorder=3)
                ax.bar(x, v, width=w, facecolor="none" if hatch else fc, edgecolor="#1a1a1a", linewidth=0.5, zorder=3)
                ax.text(x, max(v, 0) + 0.9, f"{v:.1f}".replace("-", "−"), rotation=90, va="bottom", ha="center", fontsize=6.2, zorder=4)   # a slowdown: the bar hangs below the baseline, its number stays above it
        ax.set_xticks(range(len(SWEEP_TAGS)))
        ax.set_xticklabels([lab for lab, _ in SWEEP_TAGS], fontsize=8)
        ax.tick_params(axis="x", which="both", length=0, pad=10); ax.set_xlim(-0.55, len(SWEEP_TAGS) - 0.45)      # labels below the hanging bars
        ax.set_ylim(-4.5, 64)
        ax.spines["bottom"].set_position("zero")       # the baseline is the frame's bottom edge; the frame does not continue below it
        for sp in ("left", "right"): ax.spines[sp].set_bounds(0, 64)
        ax.yaxis.set_major_locator(MultipleLocator(20)); ax.yaxis.set_minor_locator(MultipleLocator(10))
        ax.set_axisbelow(True); ax.yaxis.grid(True, which="major", color="#bdbdbd", linewidth=0.4, linestyle=(0, (3, 3)))
        ax.set_title(title, fontsize=8.5, pad=3)
    axes[0].set_ylabel("Decode speedup over LRU (%)"); axes[1].set_xlabel("Cache size (share of experts on the GPU)", labelpad=2)
    outline = lambda: Patch(facecolor="none", edgecolor="#1a1a1a", linewidth=0.5)
    fig.legend(handles=[(Patch(facecolor=fc, edgecolor=hc, linewidth=0, hatch=hatch), outline()) if hatch else Patch(facecolor=fc, edgecolor="#1a1a1a", linewidth=0.5)
                        for _, _, fc, hatch, hc in SWEEP], labels=[r[0] for r in SWEEP], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.7, handleheight=0.85, columnspacing=1.6, labelspacing=0.35)
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.9)
    save(fig, "paper_sweep")


def pipeline():
    """The system in one picture: the model on the left, the predictor and the
    prefetch policy above the two memories they act on. In the paper's font and the plots' colours (our blue and its lighter shade from
    the speed figure for fetched and protected experts, the heuristic's orange), with shaded
    rounded frames, the memories as grey blocks, bold names and black discs for the step numbers. Notation as in the Methodology section."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle
    W, H = WIDTH, 2.76
    FETCH, PROT, OURS, HEUR, GREY = C_OURS, "#6f9fe0", "#bcd0ee", "#f3c3a8", "#cfcfcf"
    FRAME, HW, DARK, EMPTY = "#f3f3f3", "#dadada", "#4d4d4d", "#ececec"          # the frames, the two memories, the selected / top-k experts, an expert slot that is neither fetched nor protected
    LW = 0.8
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def frame(x0, x1, y0, y1, title=None, tx=None, ty=None, ha="left", fc=FRAME, ls="-"):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.06", facecolor=fc, edgecolor="black", linewidth=LW, linestyle=ls, zorder=1))
        if title: ax.text(x0 + 0.09 if tx is None else tx, y1 - 0.12 if ty is None else ty, title, fontsize=8.5, fontweight="bold", va="center", ha=ha, zorder=4)

    def box(x0, x1, y0, y1, name, sub=None, fc="white", tc="black", fs=8):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=fc, edgecolor="black", linewidth=LW, zorder=3))
        xc, yc = (x0 + x1) / 2, (y0 + y1) / 2
        if sub is None: ax.text(xc, yc - 0.005, name, fontsize=fs, fontweight="bold", color=tc, va="center", ha="center", zorder=4)
        else:
            ax.text(xc, yc + 0.076, name, fontsize=fs, fontweight="bold", color=tc, va="center", ha="center", zorder=4)
            ax.text(xc, yc - 0.076, sub, fontsize=fs, color=tc, va="center", ha="center", zorder=4)

    def arrow(pts, ls="-", lw=0.9, z=5):
        """A line through the points with a head at the last one."""
        if len(pts) > 2: ax.plot([q[0] for q in pts[:-1]], [q[1] for q in pts[:-1]], color="black", linewidth=lw, linestyle=ls, solid_capstyle="butt", solid_joinstyle="miter", zorder=z)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7, color="black", linewidth=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=z))

    def step(x, y, n, text):
        """A numbered step: the number in a black disc, and what happens in that step next to it."""
        ax.add_patch(Circle((x, y), 0.088, facecolor="black", edgecolor="none", zorder=6))
        ax.text(x, y, str(n), fontsize=7.8, fontweight="bold", fontfamily="Nimbus Sans", color="white", va="center_baseline", ha="center", zorder=7)
        ax.text(x + 0.14, y - 0.004, text, fontsize=8, fontweight="bold", va="center", ha="left", zorder=7)

    def note(x, y, text, ha="center", fs=7.4): ax.text(x, y, text, fontsize=fs, va="center", ha=ha, zorder=6)

    dash = (0, (4, 2.5))
    # Everything sits on one grid: three columns (model; predictor over cache; policy over CPU DRAM) and two rows, with the frames of a
    # column sharing their left and right edges, the boxes of a row sharing their top and bottom edges, and every arrow horizontal or vertical.
    # The gaps between the columns and between the rows are wide enough for the step labels to stand clear of the frames and arrows.
    A0, A1, B0, B1, C0, C1 = 0.05, 1.25, 2.05, 4.45, 5.10, 6.70          # column edges
    T0, T1, Q0, Q1 = 1.50, 2.70, 0.06, 0.98                              # top row, bottom row
    R1, R2, GAP = 2.26, 1.80, 1.24                                       # the two lines of boxes in the top row; the middle of the gap between the rows
    SX = A1 + 0.20                                                       # the step circles between the first two columns
    # the model: the layer running now and the layer whose experts are predicted
    frame(A0, A1, Q0, T1, "MoE model", tx=(A0 + A1) / 2, ha="center", ls=dash)
    box(0.13, 1.17, R1 - 0.18, R1 + 0.18, "Layer $T{-}d$")
    arrow([(0.65, R1 - 0.18), (0.65, GAP + 0.16)], ls=(0, (1.2, 1.8)), lw=1.0); note(0.71, 1.74, "$d$ layers", ha="left")
    ax.add_patch(Rectangle((0.13, 0.16), 1.04, GAP + 0.16 - 0.16, facecolor="white", edgecolor="black", linewidth=LW, zorder=3))
    ax.text(0.19, GAP - 0.004, "Layer $T$", fontsize=8, fontweight="bold", va="center", ha="left", zorder=4)
    ax.add_patch(Rectangle((0.66, GAP - 0.09), 0.45, 0.18, facecolor=GREY, edgecolor="black", linewidth=LW, zorder=4)); ax.text(0.885, GAP - 0.004, "Router", fontsize=8, fontweight="bold", va="center", ha="center", zorder=5)
    ex = [0.19 + 0.156 * i for i in range(6)]
    for i, x in enumerate(ex): ax.add_patch(Rectangle((x, 0.52), 0.14, 0.14, facecolor=DARK if i in (1, 4) else "white", edgecolor="black", linewidth=LW, zorder=4))
    arrow([(ex[4] + 0.07, GAP - 0.09), (ex[4] + 0.07, 0.66)]); arrow([(ex[4] + 0.07, 0.90), (ex[1] + 0.07, 0.90), (ex[1] + 0.07, 0.66)])
    note(0.65, 0.36, "selected experts")
    # the predictor
    frame(B0, B1, T0, T1, "Predictor")
    box(2.14, 2.96, R1 - 0.18, R1 + 0.18, "Heuristic", "$h = W_T\\,x_{T-d}$", fc=HEUR)
    for o in (0.06, 0.03): ax.add_patch(Rectangle((2.14 + o, R2 - 0.18), 0.76, 0.36 - 0.06 + o, facecolor=OURS, edgecolor="black", linewidth=LW, zorder=2))
    box(2.14, 2.90, R2 - 0.18, R2 + 0.12, "Vote tables", "$v_1,\\ldots,v_7$", fc=OURS)
    box(3.30, 4.36, R2 - 0.18, R1 + 0.18, "Weighted combiner", "$s_e = \\omega_{T,e}\\cdot u_e + b_{T,e}$", fc=OURS)
    arrow([(2.96, R1), (3.30, R1)]); arrow([(2.96, R2), (3.30, R2)]); note(3.12, R1 + 0.09, "$\\phi(h)$"); note(3.12, R2 + 0.09, "$v_j$")
    arrow([(1.17, R1), (2.14, R1)]); step(SX, R1 + 0.17, 1, "predict")
    # the policy: what a lead does with the k best experts
    frame(C0, C1, T0, T1, "Prefetch policy")
    cw = 1.42 / 6
    for i, lab in enumerate(["1", "2", r"$\cdots$", "$k$", r"$\cdots$", "$E$"]):
        ax.add_patch(Rectangle((5.19 + cw * i, R1 - 0.09), cw, 0.18, facecolor=DARK if i < 4 else "white", edgecolor="black", linewidth=LW, zorder=3))
        ax.text(5.19 + cw * (i + 0.5), R1 - 0.005, lab, fontsize=8, color="white" if i < 4 else "black", va="center", ha="center", zorder=4)
    arrow([(4.36, R1), (5.19, R1)]); step(B1 + 0.17, R1 + 0.17, 2, "rank")
    box(5.19, 5.855, R2 - 0.18, R2 + 0.16, "Protect", "larger $d$", fc=PROT); box(5.945, 6.61, R2 - 0.18, R2 + 0.16, "Fetch", "small $d$", fc=FETCH, tc="white")
    xk, xp, xf, yb = 5.19 + 2 * cw, 5.5225, 6.2775, R1 - 0.195
    ax.plot([xk, xk], [R1 - 0.09, yb], color="black", linewidth=0.9, zorder=5)
    arrow([(xk, yb), (xp, yb), (xp, R2 + 0.16)]); arrow([(xk, yb), (xf, yb), (xf, R2 + 0.16)])
    # the two memories
    frame(B0, B1, Q0, Q1, "Expert cache (LRU) in GPU memory", tx=(B0 + B1) / 2, ha="center", fc=HW, ls=dash)
    slots = [0, 1, 0, 2, 0, 0, 1, 0, 2, 0, 0, 0, 1, 0, 2, 0]
    ax.add_patch(Rectangle((2.11, 0.14), 2.28, 0.55, facecolor="white", edgecolor="black", linewidth=LW, zorder=2))          # the slots of the cache
    for i, c in enumerate(slots): ax.add_patch(Rectangle((2.17 + 0.2786 * (i % 8), 0.46 - 0.26 * (i // 8)), 0.21, 0.17, facecolor=(EMPTY, FETCH, PROT)[c], edgecolor="black", linewidth=LW, zorder=3))
    frame(C0, C1, Q0, Q1, "All experts in CPU DRAM", tx=(C0 + C1) / 2, ha="center", fc=HW, ls=dash)
    ax.add_patch(Rectangle((5.16, 0.14), 1.48, 0.55, facecolor="white", edgecolor="black", linewidth=LW, zorder=2))          # the experts held in host memory
    for i in range(10): ax.add_patch(Rectangle((5.22 + 0.2875 * (i % 5), 0.46 - 0.26 * (i // 5)), 0.21, 0.17, facecolor=EMPTY, edgecolor="black", linewidth=LW, zorder=3))
    arrow([(xf, R2 - 0.18), (xf, Q1)]); arrow([(C0, 0.415), (B1, 0.415)]); note((B1 + C0) / 2, 0.51, "copy")
    arrow([(xp, R2 - 0.18), (xp, GAP), (4.15, GAP), (4.15, Q1)], ls=dash); note((B1 + C0) / 2, GAP + 0.10, "not evicted"); step(xp + 0.19, GAP, 3, "prefetch")
    # the target layer runs, then the predictor learns what it selected
    arrow([(B0, 0.59), (1.17, 0.59)]); step(SX, 0.59 + 0.17, 4, "run")          # the selected experts are taken from the cache
    ax.plot([1.17, 3.845], [GAP, GAP], color="black", linewidth=0.9, zorder=5)
    arrow([(2.52, GAP), (2.52, R2 - 0.18)]); arrow([(3.845, GAP), (3.845, R2 - 0.18)]); step(SX, GAP + 0.15, 5, "update")
    save(fig, "paper_pipeline", tight=False)


def numbers():
    f = lambda v: "/".join(f"{x:+.1f}" for x in v)
    print("\nrepeats and decode speedup over LRU at 25%, in percent (OLMoE / Qwen1.5 / DeepSeek-V2-Lite)")
    for lab, suite, name in ROWS + [("k at d=1; d=8 protects only", "leads", "ours: k at d=1; d=8 protects only (k)"),
                                    ("perfect: k at d=1", "leads", "perfect: k at d=1")]:
        print(f"  {lab:42s} {f([speedup(s, suite, name) for s, _ in MODELS]):22s} repeats {[len(kept(s, suite, name)) for s, _ in MODELS]}")
    g = lambda suite, name: [speedup(s, suite, name) for s, _ in MODELS]
    diff = lambda a, b: f([x - y for x, y in zip(a, b)])
    best, d1 = g("protect", P248), g("leads", D1)
    print("  protect 2,4,8 minus ProMoE (shared cache):", diff(best, g("prior", "promoe")))
    print("  d=1 minus ProMoE (shared):", diff(d1, g("prior", "promoe")), "  d=1 and 8 minus d=1:", diff(g("leads", D18), d1), "  tapered minus d=1:", diff(g("tapered", TAPER), d1))
    print("  protection added to taper:", diff(g("tapered", TAPER_P), g("tapered", TAPER)), "  protect 2,4,8 minus d=1:", diff(best, d1), "  perfect minus protect 2,4,8:", diff(g("leads", PERFECT), best))
    print("\ncache sweep (12.5% / 25% / 50%): LRU tok/s, then speedups in percent")
    tags = ("a6000_r125", "a6000_r250", "a6000_r500")
    for s, t in MODELS:
        print(f"  {t:20s} LRU " + " / ".join(f"{tok_s(s, 'leads', lru_name(s, 'leads', tg), tg):.1f}" for tg in tags))
        for name in ("ours: fetch k at d=1", "ours: fetch k at d=1 and 8", "ours: tapered*rest of k protected", "ours: k at d=1; d=8 protects only (k)",
                     "perfect: k at d=1 and 8"):
            print(f"      {name:46s} " + " / ".join(f"{speedup(s, 'leads', name, tg):+.1f}" for tg in tags))
    print("\nprefill at 25%: LRU time to first token (ms), share of it spent waiting for experts, change with each configuration")
    for s, t in MODELS:
        l = kept(s, "leads", lru_name(s, "leads")); base = mean([TTFT(r) for r in l])
        wait = mean([sum(p["stall_prefill"] for p in r["prompts"]) / sum(p["ttft"] for p in r["prompts"]) for r in l])
        ch = lambda suite, name: 100 * (mean([TTFT(r) for r in kept(s, suite, name)]) / mean([TTFT(r) for r in kept(s, suite, lru_name(s, suite))]) - 1)
        print(f"  {t:20s} LRU {base:.0f} ms, waiting {wait:.0%};  d=1 {ch('leads', D1):+.1f}%  protect 2,4,8 {ch('protect', P248):+.1f}%  "
              f"ProMoE {ch('prior', 'promoe'):+.1f}%  perfect d=1 and 8 {ch('leads', PERFECT):+.1f}%")
    for part, what in (("all", "all layers"), ("late", "layers T >= d only"), ("early", "layers T < d only (predicted across a token boundary)")):
        print(f"\naccuracy on decode tokens, {what}; gate and mlp predict across token boundaries")
        for s, t in MODELS:
            for nm, pts in scores(s, part).items():
                if pts: print(f"  {t:20s} {nm:12s} " + " ".join(f"d={d}:{a:.3f}" for d, a in pts))


if __name__ == "__main__":
    style(); os.makedirs(FIG, exist_ok=True)
    accuracy(); speed_bars(); sweep_bars(); pipeline()
    if "numbers" in sys.argv[1:]: numbers()
