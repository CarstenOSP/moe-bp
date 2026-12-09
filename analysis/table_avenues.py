"""Tables for the exploratory replay in analysis/avenues.py: every variant on every model.

Reads <results>/avenues/*.json; writes docs/tables/avenues.tex (gain over LRU, %), docs/tables/avenues_transfers.tex
(copies per decode token) and docs/tables/avenues_r20.tex (gain with 2^20-row tables minus gain with 2^13 rows, points).

  python analysis/table_avenues.py
"""
import json, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "eval"))
import protocol  # noqa: E402

A = os.path.join(protocol.RESULTS, "avenues"); T = os.path.join(ROOT, "docs", "tables")
PANELS = [("DeepSeek-V2-Lite__dev-gsm8k", "DS-V2-Lite"), ("OLMoE-1B-7B-0924__dev-gsm8k", "OLMoE 25\\%"), ("deepseek-moe-16b-chat__promoe", "DS-MoE-16B"),
          ("Qwen1.5-MoE-A2.7B-Chat__promoe", "Qwen1.5"), ("DeepSeek-V2-Lite-Chat__promoe", "DS-V2-L-Chat"), ("Mixtral-8x7B-Instruct-v0.1__hobbit", "Mixtral")]


def load(f):
    """Rows by name, with the names that contain per-model counts (k // 2, k // 3) rewritten to one form for all models."""
    p = os.path.join(A, f + ".json")
    if not os.path.exists(p): return None
    d = {r["name"]: r for r in json.load(open(p))["rows"]}
    h = next(n for n in d if "tapered k/" in n).split("tapered k/")[1].split("/")[0]          # k // 2 as it appears in the names
    out = {}
    for n, r in d.items():
        m = n.replace(f"top {h} at d=2", "top k/2 at d=2")
        if "tapered" in m: m = "ours: tapered k, k/2, k/3, 1 at d=1/2/4/8" + (", rest of k protected" if "protected" in m else "")
        out[m] = r
    out["ours: k at d=1, top k/2 at d=8"] = d[f"ours: k at d=1, top {h} at d=8"]
    return out


def tex(s):
    return s.replace("%", "\\%").replace("k+1..2k", "$k{+}1..2k$").replace("d=", "$d$=").replace("k/2", "$k/2$").replace("k/3", "$k/3$")


def table(path, cell, panels, names, note_first=None):
    rows = ["\\begin{tabular}{l" + "r" * len(panels) + "}", "\\toprule", "how the predictions are used & " + " & ".join(lab for _, lab, _ in panels) + " \\\\", "\\midrule"]
    for n in names:
        if n.startswith("perfect: k at d=1") and n == "perfect: k at d=1": rows.append("\\midrule")
        rows.append(tex(n) + " & " + " & ".join(cell(d, n) for _, _, d in panels) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(rows) + "\n")


def main():
    panels = [(f, lab, load(f)) for f, lab in PANELS]; panels = [p for p in panels if p[2]]
    names = [n for n in panels[0][2] if n != "cache only (LRU)" and "top 3 at d=8" not in n]          # top 3 = top k/2 on the first panel
    i = names.index("ours: k at d=1, top 2 at d=8") + 1; names.remove("ours: k at d=1, top k/2 at d=8"); names.insert(i, "ours: k at d=1, top k/2 at d=8")
    gain = lambda d, n: f"{(d[n]['tok_s'] / d['cache only (LRU)']['tok_s'] - 1) * 100:+.1f}" if n in d else "--"
    table(os.path.join(T, "avenues.tex"), gain, panels, names)
    table(os.path.join(T, "avenues_transfers.tex"), lambda d, n: f"{d[n]['transfers']:.1f}" if n in d else "--", panels, ["cache only (LRU)"] + names)
    big = [(f, lab, d, load(f + "__r20")) for f, lab, d in panels]; big = [b for b in big if b[3]]
    g = lambda d, n: (d[n]["tok_s"] / d["cache only (LRU)"]["tok_s"] - 1) * 100
    ours = [n for n in names if n.startswith("ours")]
    table(os.path.join(T, "avenues_r20.tex"), lambda dd, n: f"{g(dd[1], n) - g(dd[0], n):+.1f}" if n in dd[0] and n in dd[1] else "--",
          [(f, lab, (d, b)) for f, lab, d, b in big], ours)
    print("wrote avenues.tex, avenues_transfers.tex, avenues_r20.tex for", [lab for _, lab, _ in panels])


if __name__ == "__main__":
    main()
