# MVP: expert prefetching for MoE models with vote tables and a cross-layer heuristic

The code and data behind the paper's results.

A Mixture-of-Experts model runs with a fixed number of GPU slots for its experts; the other experts stay in pinned
host memory (CPU DRAM) and are copied in when a layer needs them. The code

- records which experts each layer uses (routing traces),
- predicts the experts of a layer `d` layers before it runs (`d` is the lead) with seven vote tables, the
  cross-layer heuristic and an online weighted combiner, and with the predictors of Fate, HOBBIT and ProMoE,
- runs the models with an LRU expert cache that fetches or protects the predicted experts, and times them,
- draws the paper's figures and prints the numbers quoted in its text.

## Layout

| Path | What it is |
|---|---|
| `eval/protocol.py` | the three models and the two prompt sets (`train`: 244 prompts, `promoe`: 100 test prompts) |
| `collect/collect_traces.py` | records routing traces, the heuristic's logits and the router inputs |
| `predictors/fastpred.c`, `predictors/fast.py` | our predictor (vote tables, heuristic, weighted combiner) and its replay over the traces; also writes the predictions of the heuristic alone (Fate, HOBBIT) |
| `predictors/metrics.py` | prediction accuracy |
| `predictors/trace_io.py` | trace loading |
| `baselines/build.py` | ProMoE's MLP |
| `baselines/cross_token.py` | heuristic and MLP extended to the first `d` layers of a token (accuracy figure only) |
| `runtime/models.py`, `runtime/offload.py` | model loading; the runtime that keeps the experts in host memory and copies them into GPU slots |
| `runtime/engine.py` | the expert cache: one LRU cache shared by all layers, fetching and protecting by lead |
| `runtime/replay.py` | replays the recorded predictions, or the true routing (perfect predictor), during a timed run |
| `eval/configs.py` | the timed configurations (suites `prior`, `leads`, `tapered`, `protect`) |
| `runtime/run.py` | timed runs |
| `analysis/plot_paper.py` | figures and quoted numbers |
| `results/a6000/` | the results the paper reports |
| `docs/figures/` | the figures |

## Setup

Python 3.12, a CUDA GPU, `gcc` (the C predictor is compiled on first use).

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r env/requirements.txt
```

Models and datasets are downloaded from Hugging Face on first use. Traces and prediction files are written to
`traces/` (not in the repository). Result files go to `results/run`, or to the directory named by `MOE_BP_RESULTS`.

## Pipeline

Run from the repository root. Models: `olmoe-instruct`, `qwen1.5-moe`, `dsv2-lite-chat`.

```bash
for m in olmoe-instruct qwen1.5-moe dsv2-lite-chat; do
  # 1. record traces (training set and test set)
  python collect/collect_traces.py --model $m --set train
  python collect/collect_traces.py --model $m --set promoe

  # 2. our predictor: learn on the training set, keep learning on the test set, score, write predictions
  python predictors/fast.py --model $m

  # 3. baselines: ProMoE's MLP for the timed runs (lead 1), the MLPs for the accuracy figure (leads 1, 2, 4, 8),
  #    and heuristic and MLP for the first d layers of a token
  python baselines/build.py --model $m --leads 1
  python baselines/build.py --model $m --leads 1 2 4 8 --suffix _mlp8
  python baselines/cross_token.py --model $m

  # 4. timed runs: every fifth test prompt (20 prompts), 48 output tokens, each configuration timed once
  for s in prior leads tapered protect; do python runtime/run.py --model $m --suite $s --rate 0.25 --tag a6000_r250; done
  python runtime/run.py --model $m --suite leads --rate 0.125 --tag a6000_r125
  python runtime/run.py --model $m --suite leads --rate 0.5 --tag a6000_r500
done

# 5. figures and the numbers quoted in the text
python analysis/plot_paper.py numbers                              # from results/a6000 (the paper's results)
MOE_BP_RESULTS=results/run python analysis/plot_paper.py numbers   # from your own runs
```

Each timed run prints, per configuration, whether all configurations generated the same tokens
(`identical=True`) and how many tokens differ from the trace (`trace-mismatch=0`).

Every timed configuration uses the same cache: one LRU cache shared by all layers. Only the predictions and what is
done with them (fetch or protect, by lead) differ.

## Which files back which result

Result files of the timed runs are named `run_<model>__promoe__<suite>_<tag>.json`; `<tag>` is `a6000_r125`,
`a6000_r250` or `a6000_r500` for a cache of 12.5%, 25% or 50% of the experts.

| Paper | Files in `results/a6000` |
|---|---|
| Accuracy figure (`paper_accuracy`) and the accuracy numbers | `fast_<model>__promoe_warm.json` (`tables`: our predictor; `tables_only`: the vote tables alone), `baselines_<model>_xt.json` (`gate_xt`: the heuristic; `mlp_xt`: the MLP; both with the first `d` layers predicted from the previous token) |
| Speed figure (`paper_speed`) | `..._prior_a6000_r250` (Fate, HOBBIT, ProMoE), `..._leads_a6000_r250` (fetch at lead 1, at leads 1 and 8, perfect predictor), `..._tapered_a6000_r250` (tapered fetch with and without protection), `..._protect_a6000_r250` (protection at leads 2, 4, 8) |
| Protection at lead 8 only, perfect predictor at lead 1 | `..._leads_a6000_r250` |
| Cache-size table (and `paper_sweep`, the same data as a figure) | `..._leads_a6000_r125`, `..._leads_a6000_r250`, `..._leads_a6000_r500` |
| Model table (slots, expert size, LRU speed) | `..._leads_a6000_r250` (`slots`, `expert_mb`, configuration `cache only (LRU)`) |
| Prefill paragraph | `..._leads_a6000_r250` (LRU, fetch at lead 1, perfect predictor at leads 1 and 8), `..._protect_a6000_r250`, `..._prior_a6000_r250` (`lru`, `promoe`) |
| Size of our predictor per lead | `fast_<model>__promoe_warm.json` (`size`, for the two models with 64 experts per layer) |

`paper_pipeline` is a drawing and reads no data.

## Notes on the result files

The files in `results/a6000` hold the records and fields that the paper reports.

Timed runs (`run_*.json`), per configuration and prompt:

- `seq` (the prompt's index in the test set), `dataset`, `n_prompt` (prompt tokens);
- `n_decode` and `decode_s`: tokens generated after the first one and the seconds they took, where the paper
  reports a decode speed;
- `ttft`: the time to the first token in seconds, for the configurations of the prefill paragraph;
- `stall_prefill`: the seconds the prefill waited for experts, for the LRU baseline of suite `leads` at 25%;
- the output check: `same_as_first_config` (same tokens and final logits as the first configuration of the run)
  and `mismatch` (tokens that differ from the trace).

Each file also gives the model, `L`, `E`, `k`, the number of GPU slots, the size of an expert, the settings of the
run (`args`), the hardware and library versions (`env`), and each configuration as `eval/configs.py` defines it.

Accuracy (`fast_*.json`, `baselines_*_xt.json`): for the leads 1, 2, 4 and 8, `acc_k` (the paper's accuracy) and `n`
(the number of scored token-layer pairs) over all layers (`all`). At lead 8 also for the layers `T >= d` (`late`)
and, for the heuristic and the MLP, for the first `d` layers (`early`); for our predictor `plot_paper.py` derives
the first `d` layers from `all` and `late`.

Settings that are fixed in the code: keyed vote tables have 2^13 rows (2^11 for the tables of the first `d` layers)
with 16-bit tags, counters are halved when one reaches 7, the combiner's learning rate is 0.05 (0.02 for the bias),
and for our predictor the timed runs read the 16 best-ranked experts of each prediction and fetch or protect by
rank. ProMoE's MLP has one hidden layer of width 2e6 / (h + E) and is trained for 10 epochs.
