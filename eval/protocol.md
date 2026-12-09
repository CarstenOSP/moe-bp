# Evaluation protocol (frozen 2026-11-30)

Machine-readable form: `eval/protocol.py` (models, prompt sets, input-length rules), `eval/prompts/*.json`
(one record per prompt: dataset, row, length rule, output cap), `eval/configs.py` (run configurations).
A run is fully described by `(model, prompt set, suite, memory setting)`; `runtime/run.py` stores those and
the environment in every result file.

## Machine of the reported results

The code takes its memory budget, link rate and compute profile from the machine it runs on; the results in
`results/4090/` and in the write-up were measured on this one. One RTX 4090 (24 GB) in a PCIe 4.0 slot that negotiates **×8** (16 GT/s, 8 lanes), i9-13900K, 125 GB RAM,
NVMe system disk. Measured: RAM→GPU 12.3 GB/s (`results/4090/timing_transfer.json`), 12.0 GB/s inside the
runtime. The plan was written for RTX A6000 cards on a ×16 link (25.0 GB/s); the replay covers 4 / 16 / 25 /
32 GB/s. The 24 GB budget is the physical card, not an emulation. torch 2.14.1+cu130 (2.15.0 has no cu130
wheel for this driver), transformers 5.22.2.

## Models

| name | checkpoint | role | papers | MoE layers × experts, top-k | expert (16 bit) |
|---|---|---|---|---|---|
| olmoe | allenai/OLMoE-1B-7B-0924 | development | – | 16 × 64, 8 | 12.6 MB |
| dsv2-lite | deepseek-ai/DeepSeek-V2-Lite | development | – | 26 × 64, 6 | 17.3 MB |
| ds-moe-16b | deepseek-ai/deepseek-moe-16b-chat | core | Fate, ProMoE | 27 × 64, 6 | 17.3 MB |
| qwen1.5-moe | Qwen/Qwen1.5-MoE-A2.7B-Chat | core | Fate, ProMoE | 24 × 60, 4 | 17.3 MB |
| dsv2-lite-chat | deepseek-ai/DeepSeek-V2-Lite-Chat | core | ProMoE | 26 × 64, 6 | 17.3 MB |
| mixtral | mistralai/Mixtral-8x7B-Instruct-v0.1 | core | HOBBIT, ProMoE | 32 × 8, 2 | 352 MB |

All at 16 bits, lossless. Only OLMoE fits on the card whole; every other model runs with its routed experts
in pinned host RAM (which is the setting of all three papers). The Hugging Face revision of each checkpoint
is recorded in the trace metadata. Not run: Phi-3.5-MoE (decision 4: after the core four), Qwen2-57B (needs
INT4).

## Prompt sets

| set | datasets (rows) | input (content tokens) | output | prompts |
|---|---|---|---|---|
| dev-wikitext / dev-gsm8k / dev-humaneval | rows 0–59, raw text | ≤ 256 | 160 | 60 each |
| train | ShareGPT 400–449, ChatGPT-prompts 200–249, Alpaca 400–449, GSM8K 400–449, HumanEval 120–163 | ≤ 256 | 128 | 244 |
| hobbit | Alpaca 60–89 and 100–129 | exactly 16 / exactly 128 | 128 (the 32-token result is its prefix) | 30 + 30 |
| fate-decode | ChatGPT-prompts, HumanEval, GSM8K, rows 60–79 | ≤ 64 | ≤ 1024, stop at EOS | 20 each |
| fate-prefill | same datasets, rows 80–89 | exactly 128 / 256 / 512 | 1 | 10 per dataset and length |
| promoe | ShareGPT 60–109, ChatGPT-prompts 100–149 | natural, ≤ 512 | 128 | 50 each |

Batch 1, greedy. Core models use the checkpoint's chat template; the quoted input length is the user content,
the template adds 5–25 tokens, and the full prompt length is stored with every result. "Exactly N" appends
following dataset rows until N tokens are reached and cuts there. Rows 0–59 of GSM8K / HumanEval / WikiText
(the design set) appear in no test set; `train` shares no row with a test set.

Deviations from plan.md §6, all forced by one GPU and one link at half the planned rate:
- 20 prompts per dataset for fate-decode and 10 per cell for fate-prefill (plan: 100), 50 per dataset for
  promoe (plan: 100). The papers state no counts.
- Mixtral (352 MB per expert miss, about 29 ms here): hobbit 15 + 15 prompts, train 61 prompts × 64 tokens,
  promoe 20 prompts; the Fate sets are not collected (Fate does not evaluate Mixtral).
- Timed runs use a fixed subset of each set (every s-th prompt, so all datasets and input lengths of the set
  are covered; output capped at 48 tokens, 24 for Mixtral), stated in each result file. The traces and the
  replay sweeps cover the full sets.

## Memory

Cache rate r = GPU expert slots / routed experts, grid {1/64, 1/32, 1/16, 1/8, 3/16, 1/4, 3/8, 1/2, 3/4},
with per-layer pools (ProMoE) or one global pool (ours). GPU budget B (GB) = non-expert weights + 1.5 GB
reserve (KV cache, activations) + expert cache, grid {7, 8, 12, 16, 20, 24} (Fate's formula). The headline
point is B = 24 GB: every slot that fits on the card.

## Metrics

- Decode speed = decode tokens / wall time from the end of prefill to the last token; TPOT is its inverse.
- TTFT = wall time from the request to the first token; prefill speed = prompt tokens / TTFT.
- Accuracy = |top-k predicted ∩ true| / k (ProMoE's accuracy, Fate's top-k figure). Also Fate's percentile
  rule (top quarter of experts fetched), and HOBBIT's top-1 in two readings (predicted top-1 equals true
  top-1; predicted top-1 is among the true top-k). `predictors/metrics.py`.
- Hit rate = needed experts on the GPU when their layer starts / needed experts.
- GoodPred = share of needed experts that were predicted and on the GPU in time (accuracy × fetch rate).
- Loading share = time the model stalled on expert loads / decode time.
- Normalised speed = speed / all-resident speed (measurable only for OLMoE on this card; for the other
  models the reference is the runtime's measured compute time per token, i.e. its speed with no stalls).

## Measurement

One model process per (model, set, suite); for every repeat and configuration a fresh engine (cold cache),
one warm-up prompt (the set's last prompt, not measured), then the prompts in order. Three repeats; mean
over repeats, 95% interval over prompts. No other compute job on the GPU (the desktop session holds about
0.25 GB). Every result file records driver, torch, transformers, PCIe link state and the link rate measured
during the run. Output check: generated tokens and last-step logits hashed per prompt; all configurations
must agree and must equal the trace.

## Design freeze

The predictor configuration (`predictors/fastpred.c`: 7 vote tables of 2^13 rows + gate, per-expert
combiner, learning rates 0.05 / 0.02, 3-bit counters; early tables of 2^11 rows) was fixed on the OLMoE /
DeepSeek-V2-Lite development traces (the settings come from the original study; on this machine only the
OLMoE development traces existed at freeze time) and frozen before any held-out trace was collected:
`eval/predictor_freeze.json` holds the SHA-256 of `predictors/fastpred.c`. The plan asks for a git tag; that
needs a commit and is left to the repository owner (tag the commit that contains this file). Online predictors are scored cold (empty tables at the first test prompt) and warm (replayed over the
`train` set first, the same prompts ProMoE's MLP is trained on).
