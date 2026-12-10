# moe-bp: expert "branch prediction" for MoEs

Predicting which experts a mixture-of-experts LLM will route to, so that experts kept in host RAM (or on SSD)
can be copied to the GPU before they are needed. The repository has two parts:

1. **Trace study** (828 project, November 2026): how predictable routing is and which table-based predictors
   capture it. Write-up: `findings.md`, `docs/default_configuration.pdf`.
2. **Alignment evaluation** (December 2026): the predictor measured the way Fate, HOBBIT and ProMoE evaluate
   theirs: the same models, prompt sets, memory budgets, metrics and baselines, in a real offloading runtime
   with bit-identical output, plus a replay that shares the runtime's cache code. Write-up:
   **`docs/alignment_evaluation.pdf`** (written for readers who do not know the prefetching literature).

**`docs/complete_report.pdf`** is the full record in one document: the predictor, the first timing study,
the alignment evaluation, what was tried after the design was frozen, and a log of everything that went
wrong on the way. `docs/alignment_evaluation.pdf` is the evaluation part on its own.

## Setup
See `env/README.md`. Model and dataset downloads go through the Hugging Face cache; point `HF_HOME` at a disk
with room (13 GB for OLMoE up to 90 GB for Mixtral). Gated models need a Hugging Face token (`hf auth login`
or `export HF_TOKEN=...`). `predictors/fastpred.c` is compiled with `gcc` on first use.

## Alignment evaluation

### Layout
- `eval/protocol.md`, `eval/protocol.py`, `eval/prompts/` — the frozen protocol: models, prompt sets (fixed
  prompt lists), metrics. `eval/configs.py` — every run configuration (suites `e2`, `e3`, `e4`, `e6`, `e8`).
  `eval/predictor_freeze.json` — hashes of the predictor sources when the design was frozen.
- `runtime/` — the real runtime: a transformers model whose routed experts live in pinned host RAM and are
  copied into GPU slots (`offload.py`), the cache / eviction / transfer-queue engine shared with the replay
  (`engine.py`), model loading (`models.py`), predictors as the runtime calls them (`rt_predictors.py`),
  measured runs (`run.py`), per-layer compute profile (`profile_compute.py`), the output check against the
  unmodified model (`selfcheck.py`), the copy-rate check (`linkcheck.py`).
- `collect/collect_traces.py` — routing traces collected through the runtime. `collect/queue.sh` — runs a job
  file one job at a time.
- `predictors/fastpred.c`, `predictors/fast.py` — the bounded predictor (vote tables + cross-layer gate +
  online combiner) in C and its trace-level driver; `predictors/metrics.py` — accuracy in each paper's
  definition. `baselines/build.py` — ProMoE's MLP, EAP, MoE-Infinity's matching, at trace level.
- `analysis/sim.py` — replay on a simulated clock (one tier and SSD + RAM); `eval/replay_matrix.py` — replay
  sweeps; `eval/validate_replay.py` — real run against replay.
- `eval/e1_table.py`, `eval/anchors.py`, `eval/report.py` — tables and figures of the write-up from the
  result files. `eval/inline_check.py` — inline predictions against the offline dump.
  `eval/run_moe_infinity.py` — MoE-Infinity as shipped. `eval/ssd_tier.py` — SSD tier.
  `eval/overlap_test.py` — does copying overlap with compute. `eval/compare_legacy_traces.py` — effect of an
  arithmetic fix on the traces (needs the old traces; kept for the record).
- `analysis/avenues.py`, `analysis/table_avenues.py`, `analysis/plot_avenues.py` — exploratory replay after
  the freeze: other ways to use a far prediction (fetch fewer experts, protect cached experts from eviction).
- `results/4090/` — every result reported in the write-up (measured on one RTX 4090, described in
  `eval/protocol.md`); `summary.json` holds the numbers of the tables. Files in it record the paths of the
  machine they were produced on.

### Results directory
Scripts write to and read from one directory, `$MOE_BP_RESULTS` (default `results/run`; a relative path is
taken from the repository root). To rebuild the tables and figures of the write-up from the stored results,
no GPU needed:
```bash
export MOE_BP_RESULTS=results/4090
python eval/e1_table.py && python eval/anchors.py && python eval/report.py
python analysis/table_avenues.py && python analysis/plot_avenues.py     # tables / figure of the exploratory replay
cd docs && latexmk -pdf complete_report alignment_evaluation
```
(`e1_table.py` and `anchors.py` read the traces; `report.py` alone only needs the result files.)

### Rerun on another machine
One Linux machine with one CUDA GPU. Host RAM must hold the model's experts in pinned memory (Mixtral: 90 GB;
the machine used here has 125 GB). Traces with hidden states, prediction dumps and the optional MoE-Infinity
and SSD files are large: plan for a few hundred GB of disk for all six models, and delete `traces/moe-infinity/`
and `traces/ssd/` when those stages are done. Timed jobs need the GPU and the CPU to themselves, so everything runs from one job file, one job at
a time:
```bash
export MOE_BP_RESULTS=results/mybox                           # any name
python eval/make_jobs.py setup         >> traces/jobs.txt     # link rate, copy / compute overlap (once)
for m in olmoe dsv2-lite ds-moe-16b qwen1.5-moe dsv2-lite-chat mixtral; do
  python eval/make_jobs.py $m          >> traces/jobs.txt     # collect, dumps, baselines, profile, checks, runs, replay
done
python eval/make_jobs.py report        >> traces/jobs.txt     # tables and figures
setsid nohup collect/queue.sh > /dev/null 2>&1 &              # log: $MOE_BP_RESULTS/queue.log
```
- `python eval/make_jobs.py <model> <stage ...>` prints single stages (`collect dumps profile run replay`);
  the optional stages `moe-infinity` (needs its own environment, see `env/README.md`) and `ssd` are not in
  the default list.
- Memory budget: the runs use all free memory of the GPU they run on. The protocol's budget is a 24 GB card;
  on a larger GPU set `MOE_BP_BUDGET_GB=24` before `make_jobs.py`. A model that fits entirely makes the
  offloading comparison empty.
- `touch traces/HOLD` holds the queue before the next job; `touch traces/QUEUE_EXIT` ends it when the job
  file is empty.
- `runtime/run.py` warns when host-to-GPU copies run below 80% of the rate measured in the setup step; such
  timings are not comparable (check the PCIe link with `python runtime/linkcheck.py`).

### Replay only on another machine
The replay (`analysis/sim.py`) takes everything it knows about the hardware from one file per model, the
compute profile: compute time per layer, the copy rate, and both again while the other is busy. A machine
therefore needs the profile, not the timed suites (minutes per model, about 70 for Mixtral, instead of hours):
```bash
export MOE_BP_RESULTS=results/mybox
python eval/make_jobs.py setup                  >> traces/jobs.txt
for m in olmoe dsv2-lite ds-moe-16b qwen1.5-moe dsv2-lite-chat mixtral; do
  python eval/make_jobs.py $m calibrate replay  >> traces/jobs.txt
done
setsid nohup collect/queue.sh > /dev/null 2>&1 &
```
- `calibrate` writes the profile and then checks the one thing the profile does not measure, how the replay
  combines compute and copies into stalls: a short real run (3 prompts, 4 configurations including no cache,
  25% cache so that experts are loaded on any GPU) is compared with its replay. The verdict is the last line
  of `$MOE_BP_RESULTS/validate_<model>.log`: deviation of the time per token (the write-up's machine: 1-3%),
  ordering, repeat spread. The machine has to be idle for it, as for any timed job.
- Traces and prediction dumps (`traces/*.npz`, `traces/predictions/`, about 25 GB for all six models;
  `traces/hidden/` is not needed) can be copied from a machine that collected them. A different GPU or library
  version can round differently, so a run there may generate tokens that are not in the copied trace;
  `validate_replay.py` prints how many. If that matters, recollect: `python eval/make_jobs.py <model> collect dumps`.
- `replay_matrix.py` also sweeps the link rate (4 to 32 GB/s) and the compute time (0.5x, 2x) around the
  profiled values (sections `link` and `compute` of its JSON): what a faster link or GPU would change, with no
  hardware at all.

## Trace study

### Layout
- `collect/collect_traces.py` — hooks every router Linear, runs prefill + greedy decode at batch 1,
  records full router logits per token/layer plus the Fate/HOBBIT-style "push layer l's input through
  layer l+d's router" prediction (top-2k ids and logits for d = 1..16, `--horizon`; the heuristic's logits
  for all experts, as `xlayer_full`, for d = 1..8, `--full-horizon`). One `.npz` per (model, prompt set).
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
- `env/` — environment notes and pinned requirements. Prompts are read straight from the
  datasets' parquet files via `huggingface_hub`.


### Run
```bash
# The collector runs through the offloading runtime, so a model larger than the GPU still works. Use --device to pick a GPU.
python collect/collect_traces.py --model olmoe --set dev-wikitext     # -> traces/OLMoE-1B-7B-0924__dev-wikitext.npz
python collect/collect_traces.py --model olmoe --set dev-gsm8k
python collect/collect_traces.py --model olmoe --set dev-humaneval
python analysis/headroom.py            # all OLMoE traces -> results/headroom_OLMoE-1B-7B-0924.{json,png}

python collect/collect_traces.py --model dsv2-lite --set dev-gsm8k --prefetch 1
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
`combiner.py` uses `xlayer_full` (stored by the current collector) when the traces have it and falls back to the
heuristic's top-2k logits otherwise; the corrector requires it.
Runs for different workloads are independent, so they can go on separate GPUs in parallel.
Collected traces land in `traces/` (gitignored). Findings of the trace study: `findings.md`.
Its 2026-11-21 section (bounded tables, TAGE-SC / ITTAGE variants, predictor latency) reports scratch experiments whose code is not in this repo.

## Metric
recall@k = |predicted set ∩ true top-k| / k, averaged over decode tokens only. Prefill tokens still
flow through caches and tables in order so the state is realistic.
