"""Turn every result file under <results> into the tables and figures of docs/alignment_evaluation.tex.

  python eval/report.py        -> docs/tables/*.tex, docs/figures/*.pdf, <results>/summary.json

Nothing here computes a result; it only aggregates: means over repeats, 95% intervals over prompts, ratios.
"""
import glob, json, os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "eval"))
import protocol  # noqa: E402

R = protocol.RESULTS; T = os.path.join(ROOT, "docs", "tables"); F = os.path.join(ROOT, "docs", "figures")
os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
SHORT = {k: v["id"].split("/")[-1] for k, v in protocol.MODELS.items()}
NICE = {"olmoe": "OLMoE-1B-7B", "dsv2-lite": "DeepSeek-V2-Lite", "ds-moe-16b": "DeepSeekMoE-16B-chat", "qwen1.5-moe": "Qwen1.5-MoE-A2.7B-Chat",
        "dsv2-lite-chat": "DeepSeek-V2-Lite-Chat", "mixtral": "Mixtral-8x7B-Instruct"}
ORDER = ["on-demand", "static", "lru-layer", "lru", "eap", "moe-inf", "fate", "hobbit", "promoe", "promoe-stride", "ours-near", "ours", "perfect", "perfect-far",
         "eap-paper", "fate-paper", "hobbit-paper", "promoe-paper", "ours-layer"]
LAB = {"on-demand": "on demand, no cache", "static": "Static (ProMoE's baseline)", "lru-layer": "LRU, per-layer pools", "lru": "LRU, one pool", "eap": "EAP (Fate's baseline)",
       "moe-inf": "request matching (MoE-Infinity)", "fate": "gate, top quarter (Fate)", "hobbit": "gate, 3 layers (HOBBIT)", "promoe": "MLP (ProMoE)",
       "promoe-stride": "MLP, stride (ProMoE)", "ours-near": "tables + gate, $d{=}1$ (ours)", "ours": "tables + gate, $d{=}1$ and far (ours)", "perfect": "perfect, $d{=}1$",
       "perfect-far": "perfect, $d{=}1$ and far", "eap-paper": "EAP with Fate's cache", "fate-paper": "Fate: gate + ARC, shallow layers pinned", "hobbit-paper": "HOBBIT: gate + weighted eviction",
       "promoe-paper": "ProMoE: MLP + per-layer LRU", "ours-layer": "ours with per-layer pools"}
esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
summary = {}


def J(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def write(name, lines):
    open(os.path.join(T, name + ".tex"), "w").write("\n".join(lines) + "\n")


def run_stats(res):
    """One configuration of a run file -> speed statistics."""
    reps = res["repeats"]
    tps = []; tpot = []; ttft = []; load = []
    for rep in reps:
        ps = rep["prompts"]; nd = sum(p["n_decode"] for p in ps); ds = sum(p["decode_s"] for p in ps)
        if nd: tps.append(nd / ds); tpot.append(ds / nd * 1e3); load.append(sum(p["stall_decode"] for p in ps) / ds)
        ttft.append(np.mean([p["ttft"] for p in ps]) * 1e3)
    per_prompt = np.array([[p["decode_s"] / max(p["n_decode"], 1) * 1e3 for p in rep["prompts"]] for rep in reps]).mean(0)   # mean over repeats, per prompt
    ci = 1.96 * per_prompt.std(ddof=1) / np.sqrt(len(per_prompt)) if len(per_prompt) > 1 else 0.0
    e = reps[0]["engine"]
    return dict(tps=float(np.mean(tps)) if tps else 0.0, tps_sd=float(np.std(tps)) if tps else 0.0, tpot=float(np.mean(tpot)) if tpot else 0.0, tpot_ci=float(ci),
                spread=float((max(tpot) - min(tpot)) / np.mean(tpot)) if tpot else 0.0, ttft=float(np.mean(ttft)), ttft_sd=float(np.std(ttft)), loading=float(np.mean(load)) if load else 0.0,
                hit=float(np.mean([r["engine"]["hit_rate"] for r in reps])), good=float(np.mean([r["engine"]["good_pred"] for r in reps])),
                acc=float(np.mean([r["engine"]["pred_accuracy"] for r in reps])), fetch=float(np.mean([r["engine"]["fetch_rate"] for r in reps])),
                src={s: float(np.mean([r["engine"][s] / max(r["engine"]["need"], 1) for r in reps])) for s in ("cached", "prefetched", "late", "demand")},
                identical=all(p["same_as_first_config"] for rep in reps for p in rep["prompts"]), mismatch=sum(p["mismatch"] for rep in reps for p in rep["prompts"]),
                prompts=reps[0]["prompts"], ttft_by={}, reps=len(reps), link=float(np.mean([r["link_gb_s"] for r in reps])))


def load_run(model, set_name, suite, tag):
    j = J(f"run_{SHORT[model]}__{set_name}__{suite}_{tag}.json")
    if j is None: return None
    return dict(j, stats={n: run_stats(r) for n, r in j["results"].items() if r["repeats"]})


# ---------------------------------------------------------------- models and constants
def table_models():
    rows = []
    for m in protocol.MODELS:
        p = J(f"profile_{SHORT[m]}.json")
        if p is None: continue
        L, E, k = p["L"], p["E"], p["k"]
        s = dict(L=L, E=E, k=k, expert_mb=p["expert_mb"], non_expert_gb=p["non_expert_gb"], slots=p["max_slots"], rate=p["max_slots"] / (L * E), compute=p["compute_ms_per_token"],
                 ex1=p["ex1"], link=p["profiled"]["link_gb_s"], check=p["check_sum_vs_unprofiled"], overlap=p["overlap"]["compute_ratio"], link_busy=p["overlap"]["link_gb_s_busy"],
                 tx_ms=p["expert_mb"] / p["profiled"]["link_gb_s"], prefill_err=p["prefill"]["fit_error"])
        summary.setdefault("models", {})[m] = s
        rows.append(f"{NICE[m]} & {L} & {E} & {k} & {s['expert_mb']:.1f} & {s['non_expert_gb']:.2f} & {s['slots']} ({s['rate']:.0%}) & {s['compute']:.1f} & {1e3 / s['compute']:.1f} & {s['tx_ms']:.2f} & {s['check']:.3f} & {s['overlap']:.2f} \\\\".replace("%", r"\%"))
    write("models", [r"\begin{tabular}{lrrrrrrrrrrr}", r"\toprule",
                     r"model & layers & experts & $k$ & expert & non-expert & slots at 24\,GB & compute & ceiling & transfer & sum / & busy-link \\",
                     r" & & per layer & & (MB) & (GB) & (share) & (ms/token) & (tok/s) & (ms/expert) & token & compute \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"])


# ---------------------------------------------------------------- E2: decode speed at 24 GB
def table_e2():
    for m in protocol.MODELS:
        sets = [s for s in protocol.TEST_SETS + protocol.DEV_SETS if s != "fate-prefill"]
        runs = {s: load_run(m, s, "e2", "r250" if m == "olmoe" else "b24") for s in sets}
        runs = {s: r for s, r in runs.items() if r}
        if not runs: continue
        comp = summary.get("models", {}).get(m, {}).get("compute")
        names = [n for n in ORDER if any(n in r["stats"] for r in runs.values())]
        head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{esc(s)}}}" for s in runs)
        lines = [r"\begin{tabular}{l" + "rr" * len(runs) + "}", r"\toprule", f"system & {head} \\\\", " & " + " & ".join(["tok/s", "$\\times$LRU"] * len(runs)) + r" \\", r"\midrule"]
        for n in names:
            cells = []
            for s, r in runs.items():
                st = r["stats"].get(n); lru = r["stats"].get("lru")
                cells += ["--", "--"] if st is None else [f"{st['tps']:.2f} {{\\scriptsize$\\pm${st['tps_sd']:.2f}}}", f"{st['tps'] / lru['tps']:.2f}" if lru else "--"]
            if n == "eap-paper": lines.append(r"\midrule")
            lines.append(f"{LAB[n]} & " + " & ".join(cells) + r" \\")
        if comp: lines += [r"\midrule", f"no stalls (compute only, {comp:.1f} ms/token) & " + " & ".join([f"{1e3 / comp:.2f}", "--"] * len(runs)) + r" \\"]
        lines += [r"\bottomrule", r"\end{tabular}"]
        write(f"e2_{m}", lines)
        S = summary.setdefault("e2", {}).setdefault(m, {})
        for s, r in runs.items():
            st = r["stats"]; g = lambda a, b: st[a]["tps"] / st[b]["tps"] if a in st and b in st else None
            S[s] = dict(slots=r["slots"], rate=r["slots"] / (r["L"] * r["E"]), tps={n: st[n]["tps"] for n in st}, tpot={n: st[n]["tpot"] for n in st}, tpot_ci={n: st[n]["tpot_ci"] for n in st},
                        spread={n: st[n]["spread"] for n in st}, loading={n: st[n]["loading"] for n in st}, hit={n: st[n]["hit"] for n in st},
                        ours_vs=dict(on_demand=g("ours", "on-demand"), lru=g("ours", "lru"), lru_layer=g("ours", "lru-layer"), static=g("ours", "static"), eap=g("ours", "eap"),
                                     fate=g("ours", "fate"), hobbit=g("ours", "hobbit"), promoe=g("ours", "promoe"), moe_inf=g("ours", "moe-inf"), perfect=g("ours", "perfect-far")),
                        promoe_vs=dict(lru_layer=g("promoe-paper", "lru-layer"), static=g("promoe-paper", "static")), fate_vs=dict(on_demand=g("fate-paper", "on-demand"), eap=g("fate-paper", "eap-paper")),
                        normalised={n: st[n]["tps"] * comp / 1e3 for n in st} if comp else None, identical=all(x["identical"] for x in st.values()), mismatch=sum(x["mismatch"] for x in st.values()),
                        prompts=len(next(iter(st.values()))["prompts"]), repeats=next(iter(st.values()))["reps"])
        # breakdown (E5) on the first set
        s0 = "promoe" if "promoe" in runs else list(runs)[0]
        if m == "mixtral" and "hobbit" in runs: s0 = "hobbit"
        st = runs[s0]["stats"]
        lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule", r"system & hit rate & loading & accuracy & fetch rate & GoodPred & \multicolumn{3}{c}{needed experts that were} \\",
                 r" & & share & & & & cached & prefetched in time & late / on demand \\", r"\midrule"]
        for n in [x for x in ORDER if x in st]:
            x = st[n]
            lines.append(f"{LAB[n]} & {x['hit']:.3f} & {x['loading']:.1%} & {x['acc']:.3f} & {x['fetch']:.3f} & {x['good']:.3f} & {x['src']['cached']:.3f} & {x['src']['prefetched']:.3f} & {x['src']['late'] + x['src']['demand']:.3f} \\\\".replace("%", r"\%"))
        write(f"e5_{m}", lines + [r"\bottomrule", r"\end{tabular}"])
        summary.setdefault("e5", {})[m] = dict(set=s0, rows={n: dict(hit=st[n]["hit"], loading=st[n]["loading"], acc=st[n]["acc"], fetch=st[n]["fetch"], good=st[n]["good"], src=st[n]["src"]) for n in st})


# ---------------------------------------------------------------- E3: prefill
def table_e3():
    for m in protocol.MODELS:
        r = load_run(m, "fate-prefill", "e3", "b24") or load_run(m, "hobbit", "e3", "prefill")
        if not r: continue
        st = r["stats"]; lens = sorted({p["length"] for p in next(iter(st.values()))["prompts"]})
        names = [n for n in ORDER if n in st]
        res = {}
        lines = [r"\begin{tabular}{l" + "rr" * len(lens) + "}", r"\toprule", "system & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{l} input tokens}}" for l in lens) + r" \\",
                 " & " + " & ".join(["TTFT (ms)", "tok/s"] * len(lens)) + r" \\", r"\midrule"]
        for n in names:
            cells = []; res[n] = {}
            for l in lens:
                tt = np.mean([[p["ttft"] for p in rep["prompts"] if p["length"] == l] for rep in r["results"][n]["repeats"]]) * 1e3
                npr = np.mean([p["n_prompt"] for p in r["results"][n]["repeats"][0]["prompts"] if p["length"] == l])
                cells += [f"{tt:.0f}", f"{npr / tt * 1e3:.0f}"]; res[n][l] = dict(ttft_ms=float(tt), prefill_tps=float(npr / tt * 1e3))
            lines.append(f"{LAB[n]} & " + " & ".join(cells) + r" \\")
        write(f"e3_{m}", lines + [r"\bottomrule", r"\end{tabular}"])
        summary.setdefault("e3", {})[m] = dict(set=r["set"], lengths=lens, rows=res, identical=all(x["identical"] for x in st.values()))


# ---------------------------------------------------------------- E4: memory (real points + replay curves), E7 sensitivity figures
def fig_e4_e7():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    show = ["on-demand", "static", "lru", "eap", "fate", "hobbit", "promoe", "ours", "perfect-far"]
    col = {"on-demand": "0.6", "static": "C7", "lru": "C0", "eap": "C5", "fate": "C1", "hobbit": "C4", "promoe": "C3", "ours": "C2", "perfect-far": "k", "moe-inf": "C6", "ours-near": "C8"}
    for m in protocol.MODELS:
        main = "hobbit" if m == "mixtral" else ("promoe" if protocol.MODELS[m]["role"] == "core" else "dev-wikitext")
        rp = J(f"replay_{SHORT[m]}__{main}.json")
        if rp is None: continue
        sec = rp["sections"]; L, E, k = rp["L"], rp["E"], rp["k"]
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
        for key, ax, xl in (("memory_rate", axs[0], "cache rate (share of routed experts on the GPU)"), ("memory_gb", axs[1], "GPU memory budget (GB)")):
            rows = sec.get(key, []); xk = "rate" if key == "memory_rate" else "gb"
            for n in show:
                pts = sorted((r[xk], 1e3 / r["ms_per_token"]) for r in rows if r["name"] == n)
                if pts: ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=3, color=col[n], label=LAB[n].replace("$d{=}1$", "d=1"))
            ax.set_xlabel(xl); ax.set_ylabel("decode tokens/s (replay)"); ax.grid(alpha=0.3)
            if key == "memory_rate": ax.set_xscale("log", base=2)
        real = {}
        for tag in ("r062", "r125", "r250", "r500"):
            r = load_run(m, main, "e4", tag)
            if r: real[r["slots"] / (L * E)] = r["stats"]
        for n in show:
            pts = sorted((x, st[n]["tps"]) for x, st in real.items() if n in st)
            if pts: axs[0].plot([p[0] for p in pts], [p[1] for p in pts], "*", ms=11, color=col[n], mec="k", mew=0.4)
        axs[0].set_title(f"{NICE[m]} / {main}: lines = replay, stars = measured", fontsize=9); axs[0].legend(fontsize=6.5)
        rows = sec.get("link", [])
        for n in show:
            pts = sorted((r["link"], 1e3 / r["ms_per_token"]) for r in rows if r["name"] == n)
            if pts: axs[2].plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=3, color=col[n])
        axs[2].set_xlabel("link rate (GB/s); this machine: %.1f" % rp["constants"]["gb_per_s"]); axs[2].set_ylabel("decode tokens/s (replay, 24 GB)"); axs[2].grid(alpha=0.3)
        plt.tight_layout(); plt.savefig(os.path.join(F, f"e4_{m}.pdf")); plt.close(fig)
        S = summary.setdefault("e4", {}).setdefault(m, dict(set=main))
        S["real"] = {f"{x:.4f}": {n: dict(tps=st[n]["tps"], tpot=st[n]["tpot"]) for n in st} for x, st in real.items()}
        S["replay_rate"] = {f"{r['rate']:.4f}/{r['name']}": r["ms_per_token"] for r in sec.get("memory_rate", [])}
        S["replay_gb"] = {f"{r['gb']}/{r['name']}": r["ms_per_token"] for r in sec.get("memory_gb", [])}
        S["link"] = {f"{r['link']:.1f}/{r['name']}": r["ms_per_token"] for r in sec.get("link", [])}
        S["compute"] = {f"{r['scale']}/{r['name']}": r["ms_per_token"] for r in sec.get("compute", [])}
        S["lookahead"] = {f"{r['name']}/{r['hset']}": r["ms_per_token"] for r in sec.get("lookahead", [])}
        S["fetch"] = {f"{r['name']}/{r['hset']}/{r['m']}": r["ms_per_token"] for r in sec.get("fetch", [])}
        S["slots_24gb"] = rp["slots_24gb"]; S["checks"] = rp["checks"]
        # lookahead table
        rows = sec.get("lookahead", []); hsets = list(dict.fromkeys(r["hset"] for r in rows))
        lines = [r"\begin{tabular}{l" + "r" * len(hsets) + "}", r"\toprule", "layers acted on & " + " & ".join(h.replace(",", ",\\,") for h in hsets) + r" \\", r"\midrule"]
        for n, lab in (("warm/gate", "cross-layer gate"), ("baselines/mlp", "MLP (ProMoE)"), ("warm/tables", "tables + gate (ours)"), ("perfect", "perfect")):
            cells = [next((f"{1e3 / r['ms_per_token']:.2f}" for r in rows if r["name"] == n and r["hset"] == h), "--") for h in hsets]
            if any(c != "--" for c in cells): lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
        write(f"e7_lookahead_{m}", lines + [r"\bottomrule", r"\end{tabular}"])


# ---------------------------------------------------------------- E6 ablation, E8 cost, E9 output check, validation, MoE-Infinity, SSD
def table_e6():
    for m in protocol.MODELS:
        r = None
        for s in ("promoe", "hobbit", "dev-wikitext", "dev-gsm8k"):
            r = r or load_run(m, s, "e6", "r250" if m == "olmoe" else "b24")   # OLMoE fits entirely at 24 GB: its ablation runs at a 25% cache
        if not r: continue
        st = r["stats"]; base = st["cache only"]["tps"]
        lines = [r"\begin{tabular}{lrrrrr}", r"\toprule", r"configuration & tok/s & $\times$ cache only & loading share & hit rate & GoodPred \\", r"\midrule"]
        for n in st:
            if n == "gate + all mechanisms": lines.append(r"\midrule")
            lines.append(f"{esc(n)} & {st[n]['tps']:.2f} {{\\scriptsize$\\pm${st[n]['tps_sd']:.2f}}} & {st[n]['tps'] / base:.3f} & {st[n]['loading']:.1%} & {st[n]['hit']:.3f} & {st[n]['good']:.3f} \\\\".replace("%", r"\%"))
        write(f"e6_{m}", lines + [r"\bottomrule", r"\end{tabular}"])
        summary.setdefault("e6", {})[m] = dict(set=r["set"], rows={n: dict(tps=st[n]["tps"], rel=st[n]["tps"] / base, loading=st[n]["loading"]) for n in st})


def table_e8():
    rows = []
    for m in protocol.MODELS:
        r = None
        for s in ("promoe", "hobbit", "dev-wikitext", "dev-gsm8k"):
            r = r or J(f"run_{SHORT[m]}__{s}__e8_{'r250' if m == 'olmoe' else 'b24'}.json")
        ic = [J(os.path.basename(p)) for p in glob.glob(os.path.join(R, f"inline_check_{SHORT[m]}__*.json"))]
        fj = [J(os.path.basename(p)) for p in glob.glob(os.path.join(R, f"fast_{SHORT[m]}__*_warm.json"))]
        bj = J(f"baselines_{SHORT[m]}.json")
        if not (r or ic or fj): continue
        e = dict()
        if r:
            st = {n: run_stats(x) for n, x in r["results"].items() if x["repeats"]}
            e["tps"] = {n: st[n]["tps"] for n in st}
            gi = r["results"].get("gate-inline", {}).get("repeats", [{}])[0]; ti = r["results"].get("ours-inline", {}).get("repeats", [{}])[0]
            e["gate_inline_us"] = gi.get("pred_us"); e["ours_gate_us"] = ti.get("gate_us"); e["ours_tables_us"] = ti.get("tables_us")
        if ic: e["inline_check"] = [dict(set=x["set"], compared=x["predictions_compared"], identical=x["share_identical"], gate_us=x["gate_us_per_layer"], tables_us=x["tables_us_per_layer"]) for x in ic]
        if fj: e["offline_us_per_lookup"] = float(np.mean([x["us_per_lookup"] for x in fj])); e["size"] = fj[0]["size"]
        if bj: e["mlp"] = [dict(d=x["d"], params=x["params_per_layer"], seconds=x["epochs"][-1]["seconds"], eval_acc=x["epochs"][-1]["eval_acc"], tokens=x["n_train_tokens"]) for x in bj["mlp"]]; e["sizes"] = bj["sizes"]
        summary.setdefault("e8", {})[m] = e
        f = lambda v, fmt="{:.0f}": "--" if v is None else fmt.format(v)
        tp = e.get("tps", {})
        rows.append(f"{NICE[m]} & {f(e.get('size', {}).get('tables_mb'), '{:.2f}')} & {f(e.get('offline_us_per_lookup'), '{:.1f}')} & {f(e.get('ours_tables_us'))} & {f(e.get('ours_gate_us'))} & {f(e.get('gate_inline_us'))} & "
                    f"{f(tp.get('ours-dump'), '{:.2f}')} & {f(tp.get('ours-inline'), '{:.2f}')} & {f(tp.get('gate-dump'), '{:.2f}')} & {f(tp.get('gate-inline'), '{:.2f}')} & "
                    f"{f(e['mlp'][0]['params'] / 1e6, '{:.2f}') if e.get('mlp') else '--'} & {f(e['mlp'][0]['seconds'], '{:.0f}') if e.get('mlp') else '--'} \\\\")
    if rows:
        write("e8", [r"\begin{tabular}{lrrrrrrrrrrr}", r"\toprule",
                     r" & \multicolumn{4}{c}{tables + gate (ours)} & gate & \multicolumn{4}{c}{decode tok/s in a real run} & \multicolumn{2}{c}{ProMoE MLP} \\",
                     r"model & state & offline & inline: tables & inline: gate & inline & ours, & ours, & gate, & gate, & params / layer & training \\",
                     r" & (MB / $d$) & ($\mu$s) & ($\mu$s / layer) & + copy ($\mu$s) & ($\mu$s) & dump & inline & dump & inline & (M) & (s, GPU) \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"])


def table_e9():
    rows = []
    for m in protocol.MODELS:
        j = J(f"selfcheck_{SHORT[m]}.json")
        if j is None: continue
        cfgs = j["rows"]; allsame = all(r["identical_to_first_config"] for r in cfgs)
        ref = j["reference"]; bit = all(r["logits_bit_identical_to_reference"] for r in cfgs) if ref else None
        tok = all(r["tokens_equal_reference"] for r in cfgs) if ref else None; md = max((r["max_abs_logit_diff"] or 0) for r in cfgs) if ref else None
        summary.setdefault("e9", {})[m] = dict(configs=len(cfgs), identical_across_configs=allsame, reference=ref, bit_identical=bit, tokens_equal=tok, max_abs_logit_diff=md, reference_error=(j.get("reference_error") or "")[-300:])
        refs = "none available" if not ref else ("resident on the GPU" if "resident" in ref else "accelerate cpu\\_offload")
        rows.append(f"{NICE[m]} & {len(cfgs)} & {'yes' if allsame else 'NO'} & {refs} & {'--' if tok is None else ('yes' if tok else 'NO')} & {'--' if bit is None else ('yes' if bit else 'no')} & {'--' if md is None else f'{md:.3g}'} \\\\")
    if rows:
        write("e9", [r"\begin{tabular}{lrllllr}", r"\toprule", r"model & runtime & identical across & reference (unmodified & same & logits & max $|\Delta$logit$|$ \\",
                     r" & configs & configurations & transformers model) & tokens & bit-identical & \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"])


def table_validation():
    rows = []; allv = []
    for p in sorted(glob.glob(os.path.join(R, "validate_*.json"))):
        j = json.load(open(p)); name = os.path.basename(p)[len("validate_"):-5]
        short, set_name, rest = name.split("__"); m = next(k for k, v in SHORT.items() if v == short)
        allv.append(dict(model=m, set=set_name, suite=rest, **{k: j[k] for k in ("spearman", "max_abs_dev", "mean_abs_dev", "within_15", "max_spread", "link_gb_s")}, n=len(j["rows"]),
                         ttft_mean_abs_dev=float(np.mean([abs(r["ttft_ratio"] - 1) for r in j["rows"]])), rows=j["rows"]))
        rows.append(f"{NICE[m]} & {esc(set_name)} & {esc(rest)} & {len(j['rows'])} & {j['mean_abs_dev']:.1%} & {j['max_abs_dev']:.1%} & {j['spearman']:.3f} & {allv[-1]['ttft_mean_abs_dev']:.1%} & {j['max_spread']:.1%} \\\\".replace("%", r"\%"))
    if rows:
        summary["validation"] = allv
        write("validation", [r"\begin{tabular}{lllrrrrrr}", r"\toprule", r"model & prompt set & suite & configs & \multicolumn{2}{c}{TPOT: $|$real / replay $-1|$} & rank & TTFT: mean & largest repeat \\",
                             r" & & & & mean & max & correlation & $|$real / replay $-1|$ & spread (real) \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"])


def table_moe_infinity():
    rows = []
    for p in sorted(glob.glob(os.path.join(R, "moe_infinity_*.json"))):
        j = json.load(open(p)); m = next(k for k, v in protocol.MODELS.items() if v["id"] == j["model"])
        e = dict(set=j["set"], version=j.get("moe_infinity"), ratio=j["config"]["device_memory_ratio"], error=(j.get("error") or "")[-400:] or None)
        if "repeats" in j:
            tps = [sum(r["n_decode"] for r in rep) / sum(r["decode_s"] for r in rep) for rep in j["repeats"]]
            e.update(tps=float(np.mean(tps)), tps_sd=float(np.std(tps)), ttft=float(np.mean([r["ttft"] for rep in j["repeats"] for r in rep]) * 1e3), same_tokens=j.get("tokens_equal_our_trace"))
            ours = (summary.get("e2", {}).get(m, {}).get(j["set"]) or {}).get("tps", {})
            rows.append(f"{NICE[m]} & {esc(j['set'])} & {e['ratio']:.2f} & {e['tps']:.2f} {{\\scriptsize$\\pm${e['tps_sd']:.2f}}} & {e['ttft']:.0f} & {e['same_tokens']:.0%} & ".replace("%", r"\%") + " & ".join(f"{ours[n]:.2f}" if n in ours else "--" for n in ("lru", "moe-inf", "ours")) + r" \\")
        else:
            rows.append(f"{NICE[m]} & {esc(j['set'])} & {e['ratio']:.2f} & \\multicolumn{{6}}{{l}}{{did not run (see text)}} \\\\")
        summary.setdefault("moe_infinity", {}).setdefault(m, []).append(e)
    if rows:
        write("moe_infinity", [r"\begin{tabular}{llrrrrrrr}", r"\toprule", r" & & \multicolumn{4}{c}{MoE-Infinity 0.2.2 as shipped} & \multicolumn{3}{c}{our runtime at 24\,GB, tok/s} \\",
                               r"model & prompt set & GPU memory ratio & tok/s & TTFT (ms) & same tokens & LRU & its predictor & ours \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"])


def table_e1():
    p = os.path.join(R, "e1.json")
    if not os.path.exists(p): return
    M = json.load(open(p))["models"]
    lab = [("gate", "cross-layer gate (Fate, HOBBIT)"), ("mlp", "MLP (ProMoE)"), ("eap", "EAP (Fate's baseline)"), ("moe_infinity", "request matching (MoE-Infinity)"),
           ("tables_only", "vote tables alone (ours)"), ("tables_cold", "tables + gate, cold start (ours)"), ("tables", "tables + gate, warm (ours)")]
    for m, v in M.items():
        sc = v["scores"]; s0 = next((x for x in ("promoe", "hobbit", "dev") if x in sc), None)
        if s0 is None: continue
        ds = [d for d in (1, 2, 3, 4, 8, 12, 16) if any(str(d) in sc[s0].get(n, {}) for n, _ in lab)]
        lines = [r"\begin{tabular}{l" + "r" * len(ds) + "}", r"\toprule", "predictor & " + " & ".join(f"$d{{=}}{d}$" for d in ds) + r" \\", r"\midrule"]
        for n, t in lab:
            if n not in sc[s0]: continue
            cells = []
            for d in ds:
                x = sc[s0][n].get(str(d))
                cells.append("--" if x is None or x["late"]["n"] == 0 or x["late"]["coverage"] == 0 else f"{x['late']['acc_k']:.3f}")
            if any(c != "--" for c in cells): lines.append(f"{t} & " + " & ".join(cells) + r" \\")
        write(f"e1_{m}", lines + [r"\bottomrule", r"\end{tabular}"])
        summary.setdefault("e1", {})[m] = s0


def table_anchors():
    p = os.path.join(R, "e1.json")
    if not os.path.exists(p): return
    A = json.load(open(p))["anchors"]
    lines = [r"\begin{tabular}{llp{0.34\linewidth}rrr}", r"\toprule", r"paper & model here & quantity & published & reproduced & difference \\", r" & & & & & (points) \\", r"\midrule"]
    for x in A:
        where = "its own 10\\% split" if x["set"] == "split" else esc(x["set"])
        lines.append(f"{x['paper']} & {NICE[x['model']]} & {esc(x['what'])}; {where} & {x['published']:.3f} & {x['reproduced']:.3f} & {x['diff_points']:+.1f} \\\\")
    write("anchors", lines + [r"\bottomrule", r"\end{tabular}"])


def table_ssd():
    for p in sorted(glob.glob(os.path.join(R, "ssd_*.json"))):
        j = json.load(open(p)); m = next(k for k, v in protocol.MODELS.items() if v["id"] == j["model"])
        S = summary.setdefault("ssd", {}).setdefault(m, dict(set=j["set"], ssd=j["ssd"], validation=j.get("validation"), note=j.get("ssd_note")))
        if j.get("validation"):
            lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"configuration & real (ms/token) & replay (ms/token) & real / replay \\", r"\midrule"]
            lines += [f"{esc(r['name'])} & {r['real_ms']:.1f} & {r['replay_ms']:.1f} & {r['ratio']:.3f} \\\\" for r in j["validation"]["rows"]]
            write(f"ssd_validation_{m}", lines + [r"\bottomrule", r"\end{tabular}"])
        Rw = j["sweep"]; rates = sorted({r["ram_rate"] for r in Rw}); best = {}
        lines = [r"\begin{tabular}{llr" + "r" * len(rates) + "}", r"\toprule", "SSD streams & predictor & RAM horizons & " + " & ".join(f"RAM {c:.0%}".replace("%", r"\%") for c in rates) + r" \\", r"\midrule"]
        for P_ in sorted({r["ssd_streams"] for r in Rw}):
            for pred, lab in (("none", "caches only"), ("warm/gate", "gate"), ("warm/tables", "tables + gate (ours)"), ("perfect", "perfect")):
                for mode in (("none",) if pred == "none" else ("none", "best")):
                    cells = []; rh_lab = "--"
                    for c in rates:
                        rs = [r for r in Rw if r["ssd_streams"] == P_ and r["pred"] == pred and r["ram_rate"] == c]
                        if not rs: cells.append("--"); continue
                        b = next(r for r in rs if r["rh"] == "-") if mode == "none" else min(rs, key=lambda r: r["ms_per_token"])
                        cells.append(f"{b['ms_per_token']:.1f}" + (f" ({b['rh']})" if mode == "best" else "")); best[f"{P_}/{pred}/{mode}/{c}"] = dict(ms=b["ms_per_token"], rh=b["rh"])
                    lines.append(f"{P_} & {lab} & {'none' if mode == 'none' else 'best set'} & " + " & ".join(cells) + r" \\")
            lines.append(r"\midrule")
        write(f"ssd_sweep_{m}", lines[:-1] + [r"\bottomrule", r"\end{tabular}"])
        S["sweep_best"] = best


if __name__ == "__main__":
    for fn in (table_models, table_e2, table_e3, fig_e4_e7, table_e6, table_e8, table_e9, table_validation, table_moe_infinity, table_ssd, table_anchors, table_e1):
        try: fn()
        except Exception as e:
            import traceback
            print(f"{fn.__name__} failed: {e!r}"); traceback.print_exc()
    for extra in ("e1.json",):
        j = J(extra)
        if j: summary["e1_anchors"] = j["anchors"]
    for m in protocol.MODELS:
        j = J(f"overlap_test_{SHORT[m]}.json")
        if j: summary.setdefault("overlap", {})[m] = j["rows"]
    json.dump(summary, open(os.path.join(R, "summary.json"), "w"), indent=1, default=float)
    print("wrote", len(glob.glob(os.path.join(T, "*.tex"))), "tables,", len(glob.glob(os.path.join(F, "*.pdf"))), "figures, <results>/summary.json")
