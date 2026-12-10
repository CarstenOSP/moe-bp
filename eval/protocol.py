"""The evaluation protocol in machine-readable form (plan.md section 6, WP-A). eval/protocol.md explains it.

  MODELS   the models, their role (dev = design set, core = held-out, compared with the papers)
  SETS     named prompt sets. A set is a list of parts; a part names a dataset, a range of dataset rows, how the
           input length is fixed, and the output cap. `python eval/protocol.py --write` expands every set into
           eval/prompts/<set>.json, one record per prompt (dataset, row index, length rule, output cap); those
           files are the fixed prompt lists.
  build()  turns one record into token ids for a given tokenizer.

Input-length rules. The dataset text is tokenized without special tokens ("content"):
  max N     content truncated to at most N tokens
  exact N   content is exactly N tokens: following dataset rows are appended (blank line between) until there are
            at least N, then it is cut at N
The content tokens are then wrapped in the model's chat template (prefix + content + suffix, the prefix and
suffix being the template applied to an empty user message). Input lengths quoted from the papers (16 / 128,
128 / 256 / 512, <= 64) are content lengths; the template adds 5-25 tokens depending on the model, and every
result file records the full prompt length. Dev sets use raw text without a template, as the original study.

Row ranges keep the splits apart: rows 0-59 of GSM8K / HumanEval / WikiText were used to design the predictor
(dev sets) and never appear in a test set; test parts use rows from 60; the train set (ProMoE's MLP, table
warm-up, Static's profile, EAP and MoE-Infinity statistics) uses rows that no test part touches.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# Result files and logs of a run ("<results>" in the docstrings). The results reported in docs/ are in results/4090;
# MOE_BP_RESULTS=results/4090 makes the report scripts read them. A relative path is taken from the repository root.
RESULTS = os.path.normpath(os.path.join(ROOT, os.environ.get("MOE_BP_RESULTS") or os.path.join("results", "run")))

MODELS = {
    "olmoe":          dict(id="allenai/OLMoE-1B-7B-0924", role="dev", chat=False),
    "dsv2-lite":      dict(id="deepseek-ai/DeepSeek-V2-Lite", role="dev", chat=False),
    "ds-moe-16b":     dict(id="deepseek-ai/deepseek-moe-16b-chat", role="core", chat=True, papers="Fate, ProMoE"),
    "qwen1.5-moe":    dict(id="Qwen/Qwen1.5-MoE-A2.7B-Chat", role="core", chat=True, papers="Fate, ProMoE"),
    "dsv2-lite-chat": dict(id="deepseek-ai/DeepSeek-V2-Lite-Chat", role="core", chat=True, papers="ProMoE"),
    "mixtral":        dict(id="mistralai/Mixtral-8x7B-Instruct-v0.1", role="core", chat=True, papers="HOBBIT, ProMoE"),
}
# Models outside the frozen protocol: the real-run check of analysis/avenues.py on other hardware
# (docs/zaratan_avenues_plan.md). Kept apart from MODELS so the protocol's tables and reports do not pick them up;
# spec() resolves both. They are run like core models (chat template, train + test sets).
EXTRA_MODELS = {
    "olmoe-instruct": dict(id="allenai/OLMoE-1B-7B-0924-Instruct", role="core", chat=True),
    "qwen3-30b":      dict(id="Qwen/Qwen3-30B-A3B-Instruct-2507", role="core", chat=True),
}
BY_ID = {v["id"]: dict(v, name=k) for k, v in {**MODELS, **EXTRA_MODELS}.items()}


def spec(name):
    """The entry of a model name, protocol or extra."""
    return MODELS[name] if name in MODELS else EXTRA_MODELS[name]

DATASETS = {
    "wikitext":  ("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet"),
    "gsm8k":     ("openai/gsm8k", "main/test-00000-of-00001.parquet"),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"),
    "alpaca":    ("tatsu-lab/alpaca", "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet"),
    "chatgpt":   ("MohamedRashad/ChatGPT-prompts", "train.csv"),
    "sharegpt":  ("anon8231489123/ShareGPT_Vicuna_unfiltered", "ShareGPT_V3_unfiltered_cleaned_split_no_imsorry.json"),
}


def P(dataset, start, n, mode, length, out, eos=True):
    return dict(dataset=dataset, start=start, n=n, mode=mode, length=length, out=out, eos=eos)


SETS = {
    # ---- development sets (the design was fitted on these; raw text, no chat template)
    "dev-wikitext":  [P("wikitext", 0, 60, "max", 256, 160)],
    "dev-gsm8k":     [P("gsm8k", 0, 60, "max", 256, 160)],
    "dev-humaneval": [P("humaneval", 0, 60, "max", 256, 160)],
    # ---- training split: predictor training / warm-up / profiling only
    "train": [P("sharegpt", 400, 50, "max", 256, 128), P("chatgpt", 200, 50, "max", 256, 128), P("alpaca", 400, 50, "max", 256, 128),
              P("gsm8k", 400, 50, "max", 256, 128), P("humaneval", 120, 44, "max", 256, 128)],
    # ---- HOBBIT protocol: Alpaca, 30 prompts with 16 input tokens and 30 with 128; outputs 32 and 128 (the 32-token
    #      result is the first 32 tokens of the same run)
    "hobbit": [P("alpaca", 60, 30, "exact", 16, 128, eos=False), P("alpaca", 100, 30, "exact", 128, 128, eos=False)],
    # ---- Fate protocol
    "fate-decode":  [P(d, 60, 20, "max", 64, 1024) for d in ("chatgpt", "humaneval", "gsm8k")],
    "fate-prefill": [P(d, 80, 10, "exact", n, 1) for d in ("chatgpt", "humaneval", "gsm8k") for n in (128, 256, 512)],
    # ---- ProMoE protocol: natural inputs (capped at 512 content tokens), 128 output tokens
    "promoe": [P("sharegpt", 60, 50, "max", 512, 128), P("chatgpt", 100, 50, "max", 512, 128)],
}
TEST_SETS = ["hobbit", "fate-decode", "fate-prefill", "promoe"]
DEV_SETS = ["dev-wikitext", "dev-gsm8k", "dev-humaneval"]

# Mixtral moves 352 MB per expert miss (about 29 ms on the 12 GB/s link of the test machine), so one decode token costs most of a
# second. Its sets are cut so that collection and the run matrix finish: per set a prompt-count factor and an output
# cap; None = the set is not collected (Fate does not evaluate Mixtral). See protocol.md.
SCALE = {"mixtral": {"train": dict(n=0.25, out=64), "hobbit": dict(n=0.5), "promoe": dict(n=0.2), "fate-decode": None, "fate-prefill": None}}

_cache = {}


def texts(dataset):
    """All usable rows of a dataset, in file order, as prompt strings."""
    if dataset in _cache: return _cache[dataset]
    import pandas as pd
    from huggingface_hub import hf_hub_download
    repo, fn = DATASETS[dataset]
    path = hf_hub_download(repo, fn, repo_type="dataset")
    if dataset == "wikitext":
        out = [t.strip() for t in pd.read_parquet(path)["text"] if len(t.strip()) > 600 and not t.strip().startswith("=")]
    elif dataset == "gsm8k":
        out = [q.strip() for q in pd.read_parquet(path)["question"]]
    elif dataset == "humaneval":
        out = list(pd.read_parquet(path)["prompt"])
    elif dataset == "alpaca":
        df = pd.read_parquet(path)
        out = [(i.strip() + ("\n\n" + x.strip() if isinstance(x, str) and x.strip() else "")) for i, x in zip(df["instruction"], df["input"])]
    elif dataset == "chatgpt":
        out = [str(t).strip() for t in pd.read_csv(path)["human_prompt"]]
    elif dataset == "sharegpt":
        cache = os.path.join(HERE, "..", "traces", "sharegpt_first_turns.json")
        if os.path.exists(cache):
            out = json.load(open(cache))
        else:
            out = []
            for conv in json.load(open(path)):
                turns = conv.get("conversations") or []
                t = turns[0]["value"].strip() if turns and turns[0].get("from") == "human" else ""
                if 20 <= len(t) <= 4000: out.append(t)
                if len(out) >= 2000: break
            os.makedirs(os.path.dirname(cache), exist_ok=True); json.dump(out, open(cache, "w"))
    _cache[dataset] = out
    return out


def records(set_name, model_name=None):
    """Expand a set into one record per prompt."""
    sc = SCALE.get(model_name, {}).get(set_name, {})
    out = []
    if sc is None: return out
    for part in SETS[set_name]:
        n = max(1, int(round(part["n"] * sc.get("n", 1.0))))
        cap = min(part["out"], sc.get("out", part["out"]))
        for i in range(n):
            out.append(dict(dataset=part["dataset"], index=part["start"] + i, mode=part["mode"], length=part["length"], out=cap, eos=part["eos"]))
    return out


def template_ids(tok, chat):
    """(prefix ids, suffix ids) around the user content."""
    if not chat:
        pre = tok("x").input_ids
        n_special = len(pre) - len(tok("x", add_special_tokens=False).input_ids)
        return pre[:n_special], []
    sent = "␠SENTINEL␠"
    s = tok.apply_chat_template([{"role": "user", "content": sent}], add_generation_prompt=True, tokenize=False)
    a, b = s.split(sent)
    return tok(a, add_special_tokens=False).input_ids, tok(b, add_special_tokens=False).input_ids


def build(tok, rec, chat, raw_dev=True):
    """Token ids for one record. Dev sets keep the original study's wording for GSM8K."""
    rows = texts(rec["dataset"])
    i = rec["index"] % len(rows)
    text = rows[i]
    if not chat and rec["dataset"] == "gsm8k":
        text = "Question: " + text + "\nAnswer: Let's think step by step."
    ids = tok(text, add_special_tokens=False).input_ids
    N = rec["length"]
    if rec["mode"] == "exact":
        j = i
        while len(ids) < N:
            j = (j + 1) % len(rows)
            ids = ids + tok("\n\n" + rows[j], add_special_tokens=False).input_ids
    ids = ids[:N]
    pre, suf = template_ids(tok, chat)
    return pre + ids + suf, len(ids)


if __name__ == "__main__":
    if "--write" in sys.argv:
        os.makedirs(os.path.join(HERE, "prompts"), exist_ok=True)
        for name in SETS:
            json.dump(records(name), open(os.path.join(HERE, "prompts", f"{name}.json"), "w"), indent=0)
            if name in SCALE["mixtral"] and SCALE["mixtral"][name] is not None:
                json.dump(records(name, "mixtral"), open(os.path.join(HERE, "prompts", f"{name}.mixtral.json"), "w"), indent=0)
        json.dump(dict(models=MODELS, sets=SETS, scale=SCALE, datasets=DATASETS), open(os.path.join(HERE, "protocol.json"), "w"), indent=1)
        print("wrote eval/prompts/*.json and eval/protocol.json")
    for name in SETS:
        r = records(name)
        print(f"{name:14s} prompts={len(r):4d}  parts: " + "; ".join(f"{p['dataset']} rows {p['start']}-{p['start'] + p['n'] - 1} {p['mode']} {p['length']} -> {p['out']}" for p in SETS[name]))
