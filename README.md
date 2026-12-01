# moe-bp: expert "branch prediction" for MoEs — trace study

Preliminary trace testing for the 828 project.

## Layout
- `collect/collect_traces.py` — hooks every router Linear, runs prefill + greedy decode at batch 1,
  records full router logits per token/layer plus the Fate/HOBBIT-style "push layer l's input through
  layer l+d's router" prediction for d = 1..8 (top-2k ids and logits; with `--full-xlayer` also the
  heuristic's logits for all experts, as `xlayer_full`). One `.npz` per (model, workload).
- `analysis/headroom.py` — headroom study over traces: usage skew, LRU caching, previous-token reuse,
  cross-layer router heuristic vs horizon, online counter-table predictors (bimodal, token-id, pairwise
  correlating, tournament), crude PCIe cost model, plots.
- `predictors/tage.py` — TAGE-style predictor: pairwise base table plus tagged tables keyed on a hash of
  (layer, token id, top experts of earlier layers); longest tag match wins, allocate on miss, confidence +
  useful bits. Default tables are the "ladder" `0:1,1:1,1:2,1:4`: token only, then token + top-1 / top-2 /
  top-4 experts of the source layer. Sweeps sizes and horizons in parallel and reports provider share/recall.
- `predictors/fusion.py` — online fusion: ranks experts by a per-layer weighted sum of heuristic softmax,
  pairwise votes and TAGE stored sets; weights learned online (multiplicative, no training). Reports
  singles, an oracle-selection bound, and a confidence-threshold prefetch curve (recall vs experts fetched).
- `predictors/votes.py` — summed vote tables, a perceptron / GEHL-style history predictor: several tables
  indexed by different features (source experts, token, token + top source experts, previous token,
  previous token's experts), each row one 3-bit saturating counter per expert; votes are summed per expert.
  Rows are unbounded (18-21 MB per lookahead at this trace size). `EarlyTables` in the same file predicts
  the first d layers of a token from the previous token.
- `predictors/corrector.py` — online correction of the heuristic's logits: a linear map per (layer,
  lookahead) from the heuristic's logit vector to the true router logits, updated after every layer
  (`--correct lms`: normalised LMS; `--correct rls`: RLS with forgetting). Optional, off by default.
- `predictors/combiner.py` — the main predictor: per-expert online logistic combiner over the vote tables
  (or the ladder TAGE, `--history ladder`) and the heuristic's logits, with a weight vector and a bias per
  (layer, expert) (`--weights shared` for one weight vector per layer). **Default: vote tables + raw heuristic**, the table-centred design. `--correct lms` / `rls`
  adds the online heuristic corrector (highest recall, but not a table method). One run prints the
  ablation per horizon: heuristic alone, tables alone, heuristic + tables (and the corrected rows when a
  corrector is on), both on the layers T >= d and over all layers. The first d layers of a token have no
  hidden state d layers earlier and are predicted from the previous token (`EarlyTables` in `votes.py`).
- `analysis/measure_timing.py` — measures the RAM→GPU copy time and (with `--ssd-file`) the SSD→RAM read
  time for expert-sized blocks (`results/timing_transfer.json`).
- `analysis/replay.py` — timing-aware replay: simulated clock with lead time, FIFO links and LRU caches.
  Default is one tier (RAM→GPU): sweeps cache size, horizons acted on, experts fetched and link speed.
  `--two-tier` adds the SSD below a RAM cache and sweeps both cache sizes and which horizons drive each
  tier. Reports ms per token per predictor. Reads prediction dumps written by `combiner.py --dump-predictions`.
- `docs/default_configuration.pdf` — write-up of the default configuration, the optional corrector, the
  ladder tables, and every stored prefetch-2k result (source: `docs/default_configuration.tex`).
- `traces/` — collected traces (gitignored). `results/` — analysis JSON, plots, and text logs.
- `env/` — conda environment spec and pinned requirements. Prompts are read straight from the
  datasets' parquet files via `huggingface_hub`.

## Setup
See `env/README.md` for the conda environment. Model and dataset downloads go through the Hugging Face
cache; point `HF_HOME` at a disk with room (~13 GB for OLMoE, ~30 GB for DeepSeek-V2-Lite) if your home
directory is small. Gated models need a Hugging Face token (`hf auth login` or `export HF_TOKEN=...`).

## Run
```bash
conda activate moe-bp
# one GPU with >= 16 GB is enough for OLMoE; DeepSeek-V2-Lite needs ~32 GB. Use --device to pick a GPU.
python collect/collect_traces.py --workload wikitext  --n-prompts 60 --decode-tokens 160 --full-xlayer
python collect/collect_traces.py --workload gsm8k     --n-prompts 60 --decode-tokens 160 --full-xlayer
python collect/collect_traces.py --workload humaneval --n-prompts 60 --decode-tokens 160 --full-xlayer
python analysis/headroom.py            # all OLMoE traces -> results/headroom_OLMoE-1B-7B-0924.{json,png}

python collect/collect_traces.py --model deepseek-ai/DeepSeek-V2-Lite --workload gsm8k --n-prompts 40 --decode-tokens 128 --full-xlayer
python analysis/headroom.py --traces traces/DeepSeek-V2-Lite__*.npz --expert-mb 17.3

python predictors/tage.py --sizes-kb 16 64 256                      # OLMoE, default "ladder" tables 0:1,1:1,1:2,1:4
python predictors/tage.py --tables 1:4,2:2,4:1 --tag hist124        # original 1/2/4-layer history tables (2-3 points worse)
python predictors/tage.py --traces traces/DeepSeek-V2-Lite__*.npz --no-token --tables 1:8,2:4,4:2 --tag fine
python predictors/tage.py --hit-thresh 1.0 --alloc-thresh 1.0 --alt-on-na --tag strict   # CPU-TAGE rules (worse here)

python predictors/fusion.py                                          # OLMoE: heur+base, heur+base+tage, base+tage
python predictors/fusion.py --traces traces/DeepSeek-V2-Lite__*.npz --eta 0.1

python predictors/combiner.py                                        # OLMoE: default (vote tables + raw heuristic)
python predictors/combiner.py --traces traces/DeepSeek-V2-Lite__*.npz
python predictors/combiner.py --correct lms --tag lms                # + online heuristic corrector: 1.0-2.2 points more
python predictors/combiner.py --correct rls --tag rls                # RLS corrector: 0.2-0.4 points above lms, twice the corrector state
python predictors/combiner.py --history ladder --tag ladder          # bounded alternative: 64 KB ladder TAGE + raw heuristic

# timing-aware replay: dump predictions for each configuration, measure the link, then replay
python predictors/combiner.py --dump-predictions                                     # -> traces/predictions/<model>__default.npz
python predictors/combiner.py --dump-predictions --correct lms --tag lms
python predictors/combiner.py --dump-predictions --history ladder --tag ladder
python analysis/measure_timing.py --ssd-file traces/ssd_test.bin                     # needs a GPU; writes and removes a 4 GB test file; -> results/timing_transfer.json
python analysis/replay.py                                                            # -> results/replay_OLMoE-1B-7B-0924.{json,png}
python analysis/replay.py --two-tier                                                 # SSD -> RAM -> GPU; -> results/replay2_OLMoE-1B-7B-0924.{json,png}
python analysis/replay.py --traces traces/DeepSeek-V2-Lite__*.npz                    # (dump DeepSeek predictions first, with --traces)
```
Traces must contain `xlayer_logits` (collector versions from 2025-11-10 on) for `fusion.py` and `combiner.py`.
`combiner.py` uses `xlayer_full` (collected with `--full-xlayer`) when the traces have it and falls back to the
heuristic's top-2k logits otherwise; the corrector requires it.
Runs for different workloads are independent, so they can go on separate GPUs in parallel.
Collected traces land in `traces/` (gitignored; ~220-380 MB per model-workload with `--full-xlayer`, ~70-120 MB without). Findings so far: `findings.md`.
Its 2026-11-21 section (bounded tables, TAGE-SC / ITTAGE variants, predictor latency) reports scratch experiments whose code is not in this repo.
The plan is in `plan.md`: Part 1 (2026-11-30) lays out the evaluation needed to line up with Fate, HOBBIT and ProMoE (their models, workloads, memory budgets, metrics and baselines, measured in a real runtime); none of it is started. Part 2 is the simulator plan, implemented for one and two tiers in `analysis/replay.py`.

## Metric
recall@k = |predicted set ∩ true top-k| / k, averaged over decode tokens only. Prefill tokens still
flow through caches and tables in order so the state is realistic.
