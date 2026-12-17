# Predictor accuracy: what is on this branch and how to use it

This branch is `zaratan-avenues` plus what someone needs to work on prediction accuracy without the GPU server.
Accuracy work replays recorded routing, so it needs no GPU and no quiet machine: Python 3 with NumPy and gcc are
enough (PyTorch only for the MLP and the early-token-guess scripts).

## The open problem

A prediction for layer `T` made `d` layers ahead (lead `d`) has to cross a token boundary when `T < d`: it is made
while the previous token is still running. Our predictor is weakest there. Accuracy on the generated tokens of the
`promoe` set (share of a layer's `k` true experts among the `k` predicted, all layers):

| Lead | OLMoE ours / MLP / heuristic | Qwen1.5-MoE | DeepSeek-V2-Lite |
|---|---|---|---|
| 1 | 84.7 / 82.0 / 79.8 | 77.7 / 72.9 / 74.6 | 82.3 / 78.3 / 79.9 |
| 2 | 78.8 / 78.4 / 70.2 | 70.5 / 68.8 / 65.3 | 75.5 / 74.6 / 71.2 |
| 4 | 70.5 / 73.5 / 55.2 | 61.4 / 63.4 / 53.6 | 66.2 / 69.3 / 58.7 |
| 8 | 60.5 / 68.3 / 39.8 | 49.1 / 56.2 / 38.1 | 54.8 / 62.8 / 42.7 |

"MLP" is ProMoE's MLP and "heuristic" the cross-layer gate of Fate and HOBBIT, both extended across token boundaries
(`baselines/cross_token.py`): for `T < d` they predict from the previous token's hidden state at layer `L+T-d`.
On the layers `T < d` at lead 8 the MLP is right for 60.8 / 42.9 / 56.6 % of the experts and ours for 48.4 / 26.9 / 35.7 %.

Already tried on our side (scripts and outputs in `experiments/cross_token/`), accuracy on `T < d` at lead 8:

| Change | OLMoE | Qwen1.5-MoE | DeepSeek-V2-Lite | Script |
|---|---|---|---|---|
| current predictor | 48.4 | 26.9 | 35.7 | `split.py` |
| + cross-boundary table (previous token's experts at layer `L+T-d`) | 51.2 | 30.7 | 39.5 | `xb.py` |
| + early guess of the next token | 53.0 | 33.3 | 43.8 | `lens.py`, `guess.py` |
| + both | 54.9 | 36.1 | 46.0 | `guess.py` |
| + both, 2^16 rows instead of 2^11 | 57.8 | 39.5 | 48.5 | `rows.py` |
| smarter row replacement alone | 49.1 | 27.6 | 36.5 | `rmode.py` |

## What is here

| Path | Contents |
|---|---|
| `predictors/fastpred.c`, `predictors/fast.py` | our predictor and its offline replay |
| `baselines/build.py` | ProMoE's MLP and the other prior predictors at trace level |
| `baselines/cross_token.py` | the heuristic and the MLP extended across token boundaries |
| `analysis/plot_paper.py` | the accuracy figure (`docs/figures/paper_accuracy.pdf`) and the numbers quoted in the text |
| `results/a6000/fast_*_warm.json`, `baselines_*_mlp8.json`, `baselines_*_xt.json` | accuracy scores the figure reads |
| `experiments/cross_token/` | the experiments in the table above: scripts, modified copies of `fastpred.c`, and their JSON outputs |
| `experiments/cross_token/guess_<Model>.npz` | the early next-token guess for every token and layer (output of `lens.py`) |
| `data/traces_slim/` | routing and token ids of the `train` and `promoe` traces for the three models |
| `data/predictions_slim/` | every predictor's first `k` predictions at leads 1, 2, 4, 8 on the `promoe` set |

## Quick start (no traces, no GPU)

    python experiments/cross_token/score.py

prints, for every predictor in `data/predictions_slim`, accuracy over all layers, over `T < d` and over `T >= d`.
To compare a new predictor, produce an array `[N, L, 4, k]` of expert ids for the same tokens and score it the same way.

## Running our predictor

The code reads traces from `traces/` (not in git). With only this branch:

    mkdir -p traces && cp data/traces_slim/*.npz traces/
    python predictors/fast.py --model olmoe-instruct --warm train --score promoe --dump

(`--model` is `olmoe-instruct`, `qwen1.5-moe` or `dsv2-lite-chat`.) The slim traces hold the routing and the token
ids but not the heuristic's output, so this runs the vote tables without the heuristic input. On the layers `T < d`
the predictor never uses the heuristic, so cross-token work is unaffected; on the layers `T >= d` the result is the
`tables_only` line, not the full predictor.

The scripts in `experiments/cross_token/` load a modified build of the predictor. Build each one first, for example

    cd experiments/cross_token && gcc -O3 -march=native -shared -fPIC -o libfastpred_xb.so fastpred_xb.c -lm

(`fastpred_g.c` for `guess.py` and `rows.py`, `fastpred_r.c` for `rmode.py`). They were run with the full traces;
their paths were changed to be relative to the repository for this branch and they have not been re-run since.

## What is not here, and how to get it

| Missing | Size | Needed for | How to get it |
|---|---|---|---|
| full traces `traces/<Model>__{train,promoe}.npz` (router logits, heuristic output) | 4.5 GB | the full predictor on layers `T >= d`, the heuristic | copy `traces/` from the server, or `collect/collect_traces.py` on a GPU |
| hidden states `traces/hidden/*.f16` | 17 GB | training the MLP, `baselines/cross_token.py`, `lens.py` | same |
| full prediction dumps `traces/predictions/*.npz` | 1.8 GB | timed runs; the top-16 lists instead of top-`k` | written by `predictors/fast.py --dump`, `baselines/build.py`, `baselines/cross_token.py` |

These files are over GitHub's 100 MB limit per file, which is why they are not on the branch.

## Things to keep in mind

- Predictors are warmed on the `train` set (244 prompts) and scored on the generated tokens of the `promoe` set
  (100 prompts, about 12,000 generated tokens per model). The two sets share no prompts.
- A layer without a prediction counts as a miss.
- The speed results in the report replay prediction files made with the current predictor. A more accurate predictor
  changes the accuracy figure only until the timed runs are repeated with new prediction files.
