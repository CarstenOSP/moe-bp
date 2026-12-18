"""The models and prompt sets of the paper.

  MODELS   the three models: name -> Hugging Face id.
  SETS     the two prompt sets. A set is a list of parts; a part names a dataset, a range of dataset rows, the cap on
           the input length and the cap on the output length. records() expands a set into one record per prompt.
  build()  turns one record into token ids for a given tokenizer.

Input length: the dataset text is tokenized without special tokens and truncated to at most `length` tokens. These
tokens are then wrapped in the model's chat template (prefix + text + suffix, the prefix and suffix being the
template applied to an empty user message).

  train    244 prompts from ShareGPT, ChatGPT-prompts, Alpaca, GSM8K and HumanEval: trains ProMoE's MLP and warms up
           our vote tables
  promoe   the test set: 50 first turns of ShareGPT conversations and 50 prompts of ChatGPT-prompts, the two datasets
           ProMoE uses; inputs capped at 512 tokens, up to 128 output tokens
The two sets use different dataset rows.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# Result files of a run ("<results>" in the docstrings). MOE_BP_RESULTS=results/a6000 selects the paper's results;
# a relative path is taken from the repository root.
RESULTS = os.path.normpath(os.path.join(ROOT, os.environ.get("MOE_BP_RESULTS") or os.path.join("results", "run")))

MODELS = {
    "olmoe-instruct": "allenai/OLMoE-1B-7B-0924-Instruct",
    "qwen1.5-moe":    "Qwen/Qwen1.5-MoE-A2.7B-Chat",
    "dsv2-lite-chat": "deepseek-ai/DeepSeek-V2-Lite-Chat",
}


def short(name):
    """The model's name in file names."""
    return MODELS[name].split("/")[-1]


DATASETS = {
    "gsm8k":     ("openai/gsm8k", "main/test-00000-of-00001.parquet"),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet"),
    "alpaca":    ("tatsu-lab/alpaca", "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet"),
    "chatgpt":   ("MohamedRashad/ChatGPT-prompts", "train.csv"),
    "sharegpt":  ("anon8231489123/ShareGPT_Vicuna_unfiltered", "ShareGPT_V3_unfiltered_cleaned_split_no_imsorry.json"),
}


def P(dataset, start, n, length, out):
    """n prompts from the dataset rows start .. start + n - 1, at most `length` input tokens and `out` output tokens."""
    return dict(dataset=dataset, start=start, n=n, length=length, out=out)


SETS = {
    "train": [P("sharegpt", 400, 50, 256, 128), P("chatgpt", 200, 50, 256, 128), P("alpaca", 400, 50, 256, 128),
              P("gsm8k", 400, 50, 256, 128), P("humaneval", 120, 44, 256, 128)],
    "promoe": [P("sharegpt", 60, 50, 512, 128), P("chatgpt", 100, 50, 512, 128)],
}

_cache = {}


def texts(dataset):
    """All usable rows of a dataset, in file order, as prompt strings."""
    if dataset in _cache: return _cache[dataset]
    import pandas as pd
    from huggingface_hub import hf_hub_download
    repo, fn = DATASETS[dataset]
    path = hf_hub_download(repo, fn, repo_type="dataset")
    if dataset == "gsm8k":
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


def records(set_name):
    """Expand a set into one record per prompt."""
    return [dict(dataset=part["dataset"], index=part["start"] + i, length=part["length"], out=part["out"]) for part in SETS[set_name] for i in range(part["n"])]


def template_ids(tok):
    """(prefix ids, suffix ids) of the chat template around the user's text."""
    sent = "␠SENTINEL␠"
    s = tok.apply_chat_template([{"role": "user", "content": sent}], add_generation_prompt=True, tokenize=False)
    a, b = s.split(sent)
    return tok(a, add_special_tokens=False).input_ids, tok(b, add_special_tokens=False).input_ids


def build(tok, rec):
    """The prompt's token ids for one record, chat template included."""
    rows = texts(rec["dataset"])
    ids = tok(rows[rec["index"] % len(rows)], add_special_tokens=False).input_ids[:rec["length"]]
    pre, suf = template_ids(tok)
    return pre + ids + suf
