"""How much did the decode-arithmetic bug (docs: "A bug this check caught") change the traces?

Compares the traces collected before the fix (traces/legacy_decode_f32/) with the recollected ones (traces/),
prompt by prompt: are the generated tokens the same, and while the two runs still see the same tokens, do the
routers pick the same experts? Writes <results>/legacy_trace_diff.json and docs/sections/decode_bug_scale.tex.

  python eval/compare_legacy_traces.py
"""
import glob, json, os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol  # noqa: E402
OLD = os.path.join(ROOT, "traces", "legacy_decode_f32")
NAMES = {"DeepSeek-V2-Lite": "DeepSeek-V2-Lite", "DeepSeek-V2-Lite-Chat": "DeepSeek-V2-Lite-Chat", "Mixtral-8x7B-Instruct-v0.1": "Mixtral-8x7B"}


def compare(po, pn):
    o, n = np.load(po, allow_pickle=True), np.load(pn, allow_pickle=True)
    so, sn = json.loads(str(o["meta"]))["seqs"], json.loads(str(n["meta"]))["seqs"]
    r = dict(prompts=0, same_text=0, tokens=0, aligned=0, pre_cells=0, pre_same=0, dec_cells=0, dec_same=0)
    io, in_ = o["seq_id"], n["seq_id"]
    to, tn = np.sort(o["topk"], -1), np.sort(n["topk"], -1)
    for s in range(min(len(so), len(sn))):
        ro, rn = np.flatnonzero(io == s), np.flatnonzero(in_ == s)
        if not len(ro) or not len(rn): continue
        r["prompts"] += 1; r["same_text"] += so[s]["generated"] == sn[s]["generated"]
        m = min(len(ro), len(rn)); eq = o["token_id"][ro[:m]] == n["token_id"][rn[:m]]
        c = m if eq.all() else int(np.argmin(eq))                     # rows before the two runs' inputs first differ
        r["tokens"] += max(len(ro), len(rn)); r["aligned"] += c
        same = (to[ro[:c]] == tn[rn[:c]]).all(-1)                     # [c, layers]: same expert set
        pre = o["phase"][ro[:c]] == o["phase"][ro[0]]                 # the prompt's rows
        r["pre_cells"] += int(same[pre].size); r["pre_same"] += int(same[pre].sum())
        r["dec_cells"] += int(same[~pre].size); r["dec_same"] += int(same[~pre].sum())
    return r


def main():
    out = {}
    for po in sorted(glob.glob(os.path.join(OLD, "*.npz"))):
        pn = os.path.join(ROOT, "traces", os.path.basename(po))
        if not os.path.exists(pn): continue
        model, st = os.path.basename(po)[:-4].split("__")
        out.setdefault(model, {})[st] = compare(po, pn)
    tot = {}
    for m, sets in out.items():
        t = {k: sum(s[k] for s in sets.values()) for k in next(iter(sets.values()))}
        tot[m] = t
        print(f"{m}: {t['same_text']}/{t['prompts']} prompts generate the same tokens; while inputs agree ({t['aligned'] / t['tokens']:.1%} of rows) "
              f"same expert set in {t['pre_same'] / max(1, t['pre_cells']):.4%} of prefill and {t['dec_same'] / max(1, t['dec_cells']):.4%} of decode (token, layer) cells")
    json.dump(dict(per_set=out, per_model=tot), open(os.path.join(protocol.RESULTS, "legacy_trace_diff.json"), "w"), indent=1)
    if not tot: return
    parts = [f"{NAMES.get(m, m)}: {t['same_text']} of {t['prompts']} prompts produce the same text, and {100 * t['dec_same'] / max(1, t['dec_cells']):.2f}\\% of "
             f"decode-time expert sets are the same while the two runs still see the same tokens" for m, t in tot.items()]
    pre = min(t["pre_same"] / max(1, t["pre_cells"]) for t in tot.values())
    tex = ("For scale, the old and the new traces compare as follows (" + "; ".join(parts) + "). "
           + ("Prefill routing is identical in both, as expected.\n" if pre == 1 else f"Prefill routing agrees in at least {100 * pre:.2f}\\% of cases.\n"))
    open(os.path.join(ROOT, "docs", "sections", "decode_bug_scale.tex"), "w").write(tex)


if __name__ == "__main__":
    main()
