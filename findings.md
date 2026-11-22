# Preliminary trace findings: OLMoE-1B-7B and DeepSeek-V2-Lite (2025-11-06)

*Reproducibility: numbers come from Python 3.12, torch 2.15, transformers 5.22 (see `env/`). An earlier
run under transformers 4.57 agreed on the top-k expert set for 95.5% of token-layer pairs on identical
prefill input (99.4% expert overlap); OLMoE numbers moved by at most 0.5 points between the two, and
DeepSeek's online-table numbers by ~3 points, because greedy continuations diverge after bf16 tie flips
and those predictors learn from the token sequence. Treat differences of a few points as noise at this
trace size.*

**Setup.** OLMoE-1B-7B-0924 (16 MoE layers, 64 experts, top-8), bf16 on one GPU. Three workloads
(WikiText-103 prose, GSM8K math, HumanEval code), 60 prompts each, prefill + 160 greedy decode tokens at
batch 1. 51.6k tokens total, 28.8k of them decode tokens. All numbers below are **recall@8 on decode
tokens** = fraction of the true top-8 experts that the method had ready. Scripts are in this repo; traces are not committed and regenerate with the commands in `README.md`.

## Headline

1. **Routing is load-balanced, so caching alone does not solve it.** Normalized usage entropy is 0.95
   (near uniform); the 16 most-used experts cover only 49% of traffic. An LRU cache of 32 of the 64
   experts per layer gets 81% hits; 48 per layer gets 96%. Previous-token reuse is 42%.
2. **The hidden-state heuristic (Fate/HOBBIT-style, layer T−d's input through layer T's router) is strong
   at one layer ahead and decays fast with distance.** 82% at d=1, 76% at d=2, 64% at d=4, 46% at d=8.
   With prefetch-2k (fetch 16 candidates): 96% / 92% / 83% / 65%. (The pitch's ">90%" is the 2k number.)
3. **A 32 KB online, training-free "pairwise" table is nearly flat in horizon.** Each expert chosen at
   layer T−d votes with a saturating counter for experts at layer T. 66% at d=1, 65% at d=2, 64% at d=4,
   59% at d=8; with prefetch-2k: 86% / 86% / 85% / 81%. It loses to the heuristic by 16 points at d=1,
   ties at d=4, and wins by 13 points at d=8 (16 points with prefetch-2k). Same pattern on all three
   workloads. **This supports the pitch thesis: history-based prediction gives up accuracy nearby but
   keeps it far ahead, which is exactly what the SSD→RAM tier needs.**
4. **Token id alone is a surprisingly good predictor and is known before layer 0 runs.** An unbounded
   per-(layer, token) table reaches 70% for every layer with infinite lookahead, but it is vocab-sized
   (2.3 MB); hashed to 256 KB it drops to 58%, at 64 KB to 50%. Next-token prediction (layer T of token
   t from layer T of token t−1) via the pairwise table is 54% (76% with 2k).
5. **Keying on the exact expert set is a dead end.** A table indexed by the full 8-expert set at layer
   T−d barely beats global frequency (46% vs 43%) because the key space is C(64,8); it never repeats.
   Tables need decomposed features (per-expert votes, hashed partial histories), as CPU predictors do.
6. **Crude cost (PCIe 25 GB/s, 12.6 MB per OLMoE expert, 0.5 ms per miss):** on-demand 64 ms/token,
   LRU-32 12 ms, heuristic d=1 11 ms, heuristic d=4 23 ms, pairwise d=1 22 ms, pairwise d=4 23 ms.
   The room between any current method and the oracle is 11–23 ms/token on this model, and all of it
   is misses, so combining a short-horizon heuristic with a long-horizon history table is the obvious
   next design.
7. **Current configuration (repo default, `python predictors/combiner.py`): summed vote tables + the raw
   heuristic, merged by a per-expert combiner.** Everything is learned online, with no training. Numbers
   are for d = 1 / 2 / 4 / 8, OLMoE recall@8 first, then DeepSeek-V2-Lite recall@6.
   - **Layers with a hidden state d layers earlier (T ≥ d):** 0.882 / 0.856 / 0.826 / 0.796 and
     0.833 / 0.783 / 0.722 / 0.655, against 0.822 / 0.756 / 0.637 / 0.461 and 0.801 / 0.728 / 0.628 / 0.502
     for the heuristic alone. With prefetch-2k: 0.986 / 0.976 / 0.958 / 0.935 and 0.973 / 0.944 / 0.894 /
     0.827, against 0.959 / 0.921 / 0.828 / 0.653 and 0.955 / 0.907 / 0.818 / 0.684.
   - **The first d layers of each token** have no hidden state d layers earlier, so the heuristic cannot
     predict them. A second small set of vote tables predicts them from the previous token
     (`EarlyTables`): 0.791 / 0.764 / 0.739 / 0.734 and 0.599 / 0.625 / 0.613 / 0.587 on those layers. A
     non-table linear map from the previous token's router logits gets 0.597 / 0.578 / 0.584 / 0.623 and
     0.394 / 0.431 / 0.437 / 0.448.
   - **All layers at a lead of d:** 0.876 / 0.844 / 0.804 / 0.765 and 0.824 / 0.771 / 0.705 / 0.634
     (0.982 / 0.965 / 0.937 / 0.907 and 0.965 / 0.931 / 0.874 / 0.803 with 2k), against 0.791 / 0.701 /
     0.561 / 0.429 and 0.777 / 0.686 / 0.560 / 0.411 for the raw heuristic.
   - **Settings:** seven vote tables with 3-bit counters (rows halve at 7), unbounded rows (18 / 21 MB at
     d=1); a weight vector and a bias per (layer, expert) in the combiner (`--weights shared` gives one
     vector per layer, 0.3–0.7 points lower).
   - **Options, not in the default:** `--correct lms` / `rls` adds an online linear corrector on the
     heuristic's logits (+1.0 to +2.2 points; a learned model on a hidden-state signal, not a table
     method). `--history ladder` swaps in the bounded 64 KB ladder tables: 0.868 / 0.836 / 0.796 / 0.757
     and 0.826 / 0.770 / 0.698 / 0.618.
   - **Not in the repo yet (2026-11-21 scratch experiments, last section before the pitch summary):**
     bounded tables of about 1 MB come within 0.9 points of the unbounded vote tables at every lookahead,
     and a lookup costs 1–2 µs per layer at any table size up to 1 GB.

## Per-workload (heuristic vs pairwise, recall@8)

| workload  | LRU-32 | heur d=1 | heur d=8 | pairwise d=1 | pairwise d=8 |
|-----------|--------|----------|----------|--------------|--------------|
| wikitext  | 0.78   | 0.83     | 0.52     | 0.66         | 0.57         |
| gsm8k     | 0.79   | 0.83     | 0.45     | 0.67         | 0.61         |
| humaneval | 0.88   | 0.81     | 0.42     | 0.65         | 0.60         |

Code is the most cacheable (top-32 experts cover 88% of traffic); math is the least predictable by
hidden state at long range but the most predictable by history.

## Second model: DeepSeek-V2-Lite (26 MoE layers, 64 routed experts + 2 shared, top-6)

Same three workloads, 40 prompts x 128 decode tokens, 30.6k tokens (15.3k decode). recall@6 on decode.

| method                       | d=1  | d=2  | d=4  | d=8  | next-token |
|------------------------------|------|------|------|------|------------|
| next-layer router heuristic  | 0.80 | 0.73 | 0.62 | 0.50 | –          |
| same, prefetch 2k            | 0.96 | 0.91 | 0.82 | 0.68 | –          |
| pairwise table (52 KB)       | 0.53 | 0.52 | 0.49 | 0.46 | 0.37       |
| same, prefetch 2k            | 0.72 | 0.71 | 0.69 | 0.65 | 0.56       |
| token-id table (64 KB)       | 0.37 (all horizons; 0.54 unbounded 2.7 MB)                 |
| LRU 32/layer: 0.70 · LRU 48/layer: 0.90 · previous-token reuse: 0.27 · global frequency: 0.23 |

- **Harder than OLMoE everywhere.** Usage entropy 0.98 (even flatter), the top-16 experts carry only 37%
  of traffic, LRU-32 gets 70% (OLMoE 81%), and previous-token reuse is 27% (OLMoE 42%).
- **The heuristic decays the same way** (80 → 50 over d = 1..8). **The history table is again flat**
  (53 → 46), but it starts lower, so it only approaches the heuristic at d = 8 (0.46 vs 0.50; 0.65 vs
  0.68 with 2k candidates) without catching it. On OLMoE the crossover was at d ≈ 4.
- **Token id is much weaker here** (37% hashed vs 50% on OLMoE), so the history table's win over
  token-id is larger, and the tournament chooser again adds nothing over pairwise alone.
- Cost: on-demand 108 ms/token, LRU-32 32 ms, heuristic d=1 22 ms, heuristic d=4 41 ms, pairwise
  d=1 51 ms. Shared experts (always active, resident) are excluded.

**Reading across the two models:** the shape of the result is the same (hidden-state heuristic good
near, history-based tables flat with distance), but the single-length pairwise table is not strong
enough on its own on the harder model. That argues for the TAGE-style step (longer and multiple
history lengths, tagged entries) before claiming an advantage at d = 4–8, and for fusing heuristic
and history votes rather than choosing between them.

## TAGE-style predictor (added 2025-11-06, revised 2025-11-10, `predictors/tage.py`)

Design: the pairwise vote table stays as the base; on top sit three tagged tables keyed on a hash of
(target layer, token id, coarsened expert sets at the last 1, 2, 4 layers before the source layer,
using the top 4 / 2 / 1 experts respectively). Each entry stores a tag, the top-k set, a 2-bit
confidence and a 2-bit useful counter (~9 bytes). Longest tag match answers; allocate on a miss in the
shortest longer table with a free useful bit. Two departures from CPU TAGE, both measured: an entry
counts as a hit at recall ≥ 0.75 and allocation triggers below 0.875 (exact-set rules are 1–2 points
worse), and a just-allocated entry is trusted rather than deferring to the alternate (deferring costs
3–4 points: a set stored one token ago is already a good guess). Sizes below are the tagged tables; the
base adds 32 KB (OLMoE) / 52 KB (DeepSeek).

**OLMoE-1B-7B, recall@8 (64 KB tagged)**

| method                     | d=1  | d=2  | d=4  | d=8  |
|----------------------------|------|------|------|------|
| next-layer router heuristic| 0.82 | 0.76 | 0.64 | 0.46 |
| pairwise base alone        | 0.66 | 0.65 | 0.64 | 0.59 |
| TAGE 16 KB                 | 0.72 | 0.71 | 0.70 | 0.68 |
| TAGE 64 KB                 | 0.74 | 0.73 | 0.72 | 0.70 |
| TAGE 256 KB                | 0.75 | 0.74 | 0.73 | 0.71 |
| TAGE 64 KB, prefetch 2k    | 0.89 | 0.89 | 0.88 | 0.86 |
| heuristic, prefetch 2k     | 0.96 | 0.92 | 0.83 | 0.65 |

- The tagged tables answer ~52–62% of lookups at 64 KB and are right ~77–82% of the time when they do,
  versus ~58–65% for the base on the lookups left to it.
- Gain over the pairwise base is +8 points at d=1 and +10 at d=8; the curve is nearly flat.
  **Crossover with the heuristic moves from d≈4 to d≈2**, and at d=8 TAGE leads by 24 points (21 with
  2k candidates). 16 KB already captures most of the gain.
- Folding the token id into the keys is worth ~1–2 points; coarsening matters (keys on the full
  top-8 / top-4 / top-2 lose ~1.5 points because long histories repeat less).

**DeepSeek-V2-Lite, recall@6 (64 KB tagged)**

| method                     | d=1  | d=2  | d=4  | d=8  |
|----------------------------|------|------|------|------|
| next-layer router heuristic| 0.80 | 0.73 | 0.62 | 0.50 |
| pairwise base alone        | 0.53 | 0.52 | 0.49 | 0.46 |
| TAGE 16 KB                 | 0.56 | 0.55 | 0.53 | 0.50 |
| TAGE 64 KB                 | 0.58 | 0.57 | 0.55 | 0.52 |
| TAGE 256 KB                | 0.60 | 0.59 | 0.56 | 0.54 |
| TAGE 64 KB, prefetch 2k    | 0.75 | 0.74 | 0.72 | 0.69 |
| heuristic, prefetch 2k     | 0.96 | 0.91 | 0.82 | 0.68 |

- Smaller gain (+5 to +6 points over the base). Tagged tables cover only 35–41% of lookups and are
  less accurate when they hit (~66–75%), so the harder routing shows up as fewer repeating histories.
  TAGE passes the heuristic at d=8 (0.52 vs 0.50; 0.69 vs 0.68 with 2k).

**Takeaway.** History alone (TAGE) is a clear win far ahead on OLMoE and a marginal one on DeepSeek,
and it never approaches the heuristic one layer ahead. The two signals are complementary, which is what
the fusion experiment below tests.

## Online fusion of heuristic + history (added 2025-11-10, `predictors/fusion.py`)

Each source gives a score per expert in [0, 1]: softmax of the heuristic's logits over its 2k
candidates (now stored in the traces as `xlayer_logits`), the pairwise votes normalized, and the TAGE
stored set scaled by confidence when a tag matches. The fused score is a per-layer weighted sum; the
prefetch set is its top k (or 2k). Weights start uniform and are updated online after every layer by
multiplicative weights on each source's own recall (η = 0.1), so they are learned per layer and
horizon with no training and a few hundred bytes of state. Also reported: an oracle-selection bound
(best single source per prediction) and a confidence-threshold policy that fetches every expert whose
fused score is at least τ times the top score.

**recall@k on decode tokens, 64 KB TAGE + 32/52 KB base + weights**

| OLMoE-1B-7B                 | d=1  | d=2  | d=4  | d=8  |
|-----------------------------|------|------|------|------|
| heuristic alone             | 0.82 | 0.76 | 0.64 | 0.46 |
| TAGE selection (above)      | 0.74 | 0.73 | 0.72 | 0.70 |
| fused heur + base           | 0.82 | 0.76 | 0.68 | 0.60 |
| **fused heur + base + TAGE**| **0.83** | **0.79** | **0.74** | **0.70** |
| oracle select (bound)       | 0.87 | 0.83 | 0.79 | 0.75 |
| fused, prefetch 2k          | 0.96 | 0.94 | 0.90 | 0.86 |
| heuristic, prefetch 2k      | 0.96 | 0.92 | 0.83 | 0.65 |

| DeepSeek-V2-Lite            | d=1  | d=2  | d=4  | d=8  |
|-----------------------------|------|------|------|------|
| heuristic alone             | 0.80 | 0.73 | 0.62 | 0.50 |
| TAGE selection (above)      | 0.58 | 0.57 | 0.55 | 0.52 |
| fused heur + base           | 0.80 | 0.73 | 0.62 | 0.50 |
| **fused heur + base + TAGE**| **0.80** | **0.73** | **0.64** | **0.56** |
| oracle select (bound)       | 0.82 | 0.77 | 0.70 | 0.62 |
| fused, prefetch 2k          | 0.96 | 0.91 | 0.82 | 0.72 |
| heuristic, prefetch 2k      | 0.96 | 0.91 | 0.82 | 0.68 |

- **Fusion is never worse than the best single source and is better than all of them from d=2 on.**
  On OLMoE it beats the heuristic by 3 / 10 / 24 points at d = 2 / 4 / 8 and TAGE selection by
  9 / 6 / 2 / 0. On DeepSeek it matches the heuristic nearby and beats it by 1.4 / 6 points at d = 4 / 8.
- The learned weights do what the design predicts: the heuristic gets ~all the weight at d=1 and TAGE
  ~all of it at d=8, with the handover around d=2 (OLMoE) or d=4–8 (DeepSeek). The pairwise base gets
  zero weight whenever TAGE is present: TAGE subsumes it.
- Fusion sits 3–6 points under the oracle-selection bound, so a smarter chooser could still add a
  few points, but most of the available gain is captured.
- **Confidence-threshold prefetch** gives a smooth recall-vs-bandwidth curve. On OLMoE at d=1, fetching
  ~11 experts per layer (τ = 0.3) gets 0.90, between the fixed-k 0.83 and the fixed-2k 0.96 at 16; at
  d=8 the same τ gets 0.75 at ~10 experts where the heuristic needs 16 to reach 0.65.

**Reading.** The pitch's two-level story holds and the two levels can be one predictor: a single fused
ranking is as good as the heuristic one layer ahead and far better than it at long horizons, learning
its own handover point per layer with no training and ~100 KB of state. The remaining gap is on the
harder model nearby (DeepSeek d=1–2 is pure heuristic territory) and the 3–6 points to the oracle bound.

## Ladder tables and per-expert combiner (added 2026-11-13, `predictors/combiner.py`)

Two changes to the design above, both at the same 64 KB of tagged tables and both still online with no
training. The ladder is the default layout for `tage.py` and `fusion.py`; the TAGE and fusion tables in the
two sections above are for the original `1:4,2:2,4:1` tables, and `results/` now holds the new layout. In
`combiner.py` the ladder is `--history ladder`; the combiner's default history is the vote tables of the
next section. Traces were re-collected with `--full-xlayer` (heuristic logits for all 64 experts); every
other array is bit-identical to before.

**1. Ladder tables (`--tables 0:1,1:1,1:2,1:4`).** A per-lookup breakdown showed the old tables' error was
coverage, not accuracy: a tagged entry was right 79–85% of the time when it answered (OLMoE), but answered
only 53% of lookups, and even with unlimited memory the (token, top-4 experts) key had been seen before on
only 72% of lookups on OLMoE and 48% on DeepSeek. The ladder keeps one layer of history at increasing
specificity: token only, then token + top-1 / top-2 / top-4 experts of the source layer.

| TAGE alone, recall@k (64 KB) | d=1  | d=2  | d=4  | d=8  |
|------------------------------|------|------|------|------|
| OLMoE, original tables       | 0.74 | 0.73 | 0.72 | 0.70 |
| OLMoE, ladder                | 0.76 | 0.75 | 0.75 | 0.73 |
| DeepSeek, original tables    | 0.58 | 0.57 | 0.55 | 0.53 |
| DeepSeek, ladder             | 0.60 | 0.59 | 0.58 | 0.56 |

- The base table's share of answers falls from 47% to 20% (OLMoE) and 65% to 26% (DeepSeek) at d=1.
- Tested at 64 KB and **not** helpful: an 8-layer history tier, more experts per layer in the key, a larger
  token-only tier, tags under 8 bits, dropping the layer or the token from the key, voting across matching
  tiers, a learned weight per tier, and choosing the tier by a per-entry track record or by recency.
  8-bit tags and token ids bucketed to 4,096 cost ≤ 0.2 points, so entries can shrink.

**2. Per-expert combiner.** Fusion's multiplicative weights act as a per-layer switch between sources, so
they cannot re-rank experts near the top-k boundary, where most of the loss is (fused recall was 0.835 at
k but 0.967 at 2k on OLMoE, d=1). The combiner scores every expert with an online logistic model per
target layer: four inputs (heuristic logit, base vote share, in the TAGE answer, used by the previous token
at this layer) plus a learned bias per (layer, expert); one SGD step after each prediction. Since
2026-11-19 every expert has its own four weights (0.3–0.7 points better than one vector per layer), so the
state is 320 numbers per layer. The combiner rows below are `--history ladder` in that current form
(`results/combiner_<model>_ladder.json`).

| recall@k on decode tokens     | d=1  | d=2  | d=4  | d=8  |
|-------------------------------|------|------|------|------|
| **OLMoE-1B-7B**               |      |      |      |      |
| heuristic alone               | 0.82 | 0.76 | 0.64 | 0.46 |
| fusion, ladder tables         | 0.83 | 0.79 | 0.76 | 0.73 |
| **combiner**                  | **0.87** | **0.84** | **0.80** | **0.76** |
| heuristic, prefetch 2k        | 0.96 | 0.92 | 0.83 | 0.65 |
| combiner, prefetch 2k         | 0.98 | 0.97 | 0.95 | 0.91 |
| **DeepSeek-V2-Lite**          |      |      |      |      |
| heuristic alone               | 0.80 | 0.73 | 0.63 | 0.50 |
| fusion, ladder tables         | 0.80 | 0.74 | 0.64 | 0.58 |
| **combiner**                  | **0.83** | **0.77** | **0.70** | **0.62** |
| heuristic, prefetch 2k        | 0.96 | 0.91 | 0.82 | 0.68 |
| combiner, prefetch 2k         | 0.97 | 0.94 | 0.88 | 0.80 |

- Over the heuristic the combiner gains 5 / 8 / 16 / 30 points on OLMoE and 2.5 / 4 / 7 / 12 on DeepSeek at
  d = 1 / 2 / 4 / 8. Over the original fusion it gains 3–5 points on OLMoE and 3–6 on DeepSeek.
- The three ablation bullets below were measured on 2026-11-13 with one weight vector per layer; they have
  not been repeated with per-expert weights.
- Leave-one-out: the heuristic logit is worth 1.4–1.8 points at d=1 and nothing at d=8; the per-expert bias
  0.9–1.8 (growing with d); the base vote share 1.2 at d=8 (it is the only graded signal over all 64
  experts, and 15–22% of the true experts at d=8 are in neither the heuristic's 2k list nor the TAGE
  answer); the TAGE answer 0.6 at d=8; the previous-token flag 0.3–0.4. TAGE confidence, the heuristic's
  in-list / in-top-k flags and a tier-vote fraction added ≤ 0.2 each and were dropped.
- Full heuristic logits add ≤ 0.8 points at k and ~1 point at 2k over the top-2k logits.
  `--heur-scale all` is better at d ≥ 4 (+0.9 OLMoE, +1.4 DeepSeek at d=8) but 1.1 points worse at d=1
  on DeepSeek.
- One untuned configuration: fixed learning rates, no per-horizon choices.
- Crude cost, with compute measured at 16 ms/token (OLMoE) and 28 ms/token (DeepSeek) on an RTX A6000,
  for the current default (vote tables + raw heuristic) at d=1 over all layers: 3.3× / 2.9× over on-demand
  loading at k and 4.6× / 4.3× at 2k (ceilings 5.0× / 4.8×); the raw heuristic gets 2.7× / 2.6× and
  3.9× / 3.8×. These are upper bounds: the model counts a correct prediction as free regardless of lead
  time, link queuing or cache capacity.

## Vote tables and heuristic corrector (added 2026-11-13, `predictors/votes.py`, `predictors/corrector.py`)

Two further components, each scored alone and together by `predictors/combiner.py`. Both are online.

**Corrector.** A linear map per (target layer, lookahead) from the heuristic's 64 logits to the true router
logits, updated after every layer (the true logits are free labels). It starts as the identity. Its gain
comes from continual adaptation to the text being generated, not from a fixed, model-level error in the
heuristic (added 2026-11-18): scored on wikitext with the map trained on the other two workloads, the
online map lifts OLMoE recall@8 from 0.83 / 0.77 / 0.66 / 0.52 to 0.88 / 0.84 / 0.79 / 0.73; with updates
delayed by 32 tokens it reaches 0.87 / 0.83 / 0.78 / 0.71, by 256 tokens 0.84 / 0.79 / 0.72 / 0.65; frozen
before wikitext it gives no gain (0.82 / 0.74 / 0.62 / 0.50 for a least-squares fit, far worse for LMS).
DeepSeek-V2-Lite shows the same pattern. So the corrector is a history learner in linear form: it does the
same kind of job as the tables and depends on the stream being local (one sequence at a time).

**Vote tables.** In place of "one stored set per entry, longest match wins", several tables each hold a
row of saturating counters, one per expert, and the rows read for a lookup are summed per expert with
learned weights (perceptron / GEHL style). Same-token tables are indexed by the source experts (the
pairwise table), the token, and the token with its top-1 / top-2 source experts; cross-token tables by the
previous token and by the previous token's experts at the same layer. Every table updates on every lookup.

| recall@k on decode tokens, layers T ≥ d | d=1   | d=2   | d=4   | d=8   |
|-----------------------------------------|-------|-------|-------|-------|
| **OLMoE-1B-7B**                         |       |       |       |       |
| heuristic alone                         | 0.822 | 0.756 | 0.637 | 0.461 |
| corrected heuristic alone (LMS)         | 0.873 | 0.839 | 0.792 | 0.726 |
| ladder tables alone (64 KB)             | 0.757 | 0.755 | 0.746 | 0.732 |
| vote tables alone                       | 0.822 | 0.817 | 0.807 | 0.791 |
| raw heuristic + ladder tables           | 0.868 | 0.836 | 0.796 | 0.757 |
| **raw heuristic + vote tables (default)** | **0.882** | **0.856** | **0.826** | **0.796** |
| corrected heuristic + vote tables       | 0.892 | 0.868 | 0.839 | 0.806 |
| default, prefetch 2k                    | 0.986 | 0.976 | 0.958 | 0.935 |
| corrected + vote tables, prefetch 2k    | 0.991 | 0.984 | 0.971 | 0.952 |
| **DeepSeek-V2-Lite**                    |       |       |       |       |
| heuristic alone                         | 0.801 | 0.728 | 0.628 | 0.502 |
| corrected heuristic alone (LMS)         | 0.845 | 0.788 | 0.711 | 0.615 |
| ladder tables alone (64 KB)             | 0.601 | 0.594 | 0.579 | 0.557 |
| vote tables alone                       | 0.681 | 0.672 | 0.654 | 0.628 |
| raw heuristic + ladder tables           | 0.826 | 0.770 | 0.698 | 0.618 |
| **raw heuristic + vote tables (default)** | **0.833** | **0.783** | **0.722** | **0.655** |
| corrected heuristic + vote tables       | 0.850 | 0.804 | 0.744 | 0.676 |
| default, prefetch 2k                    | 0.973 | 0.944 | 0.894 | 0.827 |
| corrected + vote tables, prefetch 2k    | 0.983 | 0.961 | 0.919 | 0.858 |

The table is the current state of `results/combiner_<model>[_lms|_ladder].json`: 3-bit counters and
per-expert combiner weights (both since 2026-11-19).

- **The corrector is the largest single step on the heuristic alone:** +5 / +8 / +16 / +27 points over the
  raw heuristic on OLMoE and +4 / +6 / +8 / +11 on DeepSeek. It needs the full matrix: a per-expert offset
  alone gets about a quarter of that on OLMoE and makes DeepSeek worse.
- **The vote tables beat the ladder tables by ~6 points (OLMoE) and 7–8 (DeepSeek)** with no heuristic.
  On their own they pass the corrected heuristic from d=4 on OLMoE (0.807 vs 0.792) and at d=8 on
  DeepSeek (0.628 vs 0.615).
- **Tables + raw heuristic, with no corrector, is a complete design and the repo default:** 1.4–3.9 points
  over the ladder configuration on OLMoE and 0.7–3.7 on DeepSeek. On OLMoE it is ahead of the corrected
  heuristic alone at every lookahead (by 0.9 points at d=1, 7.0 at d=8); on DeepSeek it is 1.2 and 0.5
  points behind at d=1 and d=2 and ahead from d=4.
- **The two overlap.** On top of the corrected heuristic the vote tables add 1.9 / 2.9 / 4.7 / 8.0 points on
  OLMoE and 0.5 / 1.6 / 3.3 / 6.1 on DeepSeek. On top of the default the corrector adds 1.0–1.3 points on
  OLMoE and 1.7–2.2 on DeepSeek. The corrector is itself learning from recently observed routing, as the
  tables do.
- **Cross-token tables** (previous token, previous token's experts) need nothing from the current token's
  layers, so they cover the first d layers of a token, where the heuristic does not exist. Those layers
  are now predicted by `EarlyTables` and scored: see headline item 7 for the early-layer and all-layer
  numbers. Over all layers the default leads the corrected heuristic alone (with a linear map for the
  early layers) by 2.0 / 3.8 / 6.4 / 9.1 points on OLMoE; on DeepSeek it is 0.4 points behind at d=1 and
  ahead by 1.1 / 3.6 / 7.1 from d=2.
- **Corrector details.** Normalised LMS (`--correct lms`; one 64×65 matrix per layer) is 0.4–2.4 points
  below RLS with a covariance (twice the state) when the corrected heuristic is used alone, and 0.2–0.4
  points below it with the vote tables. Forgetting helps: the best fixed factor is 0.99–0.995, and RLS
  with forgetting diverges unless the covariance trace is capped. A bank of maps with different
  forgetting, blended by recent error, beats the best fixed factor by 0.3–0.5 points at 3–6× the state
  (measured 2026-11-13, not in the repo).
- **Counter width.** Rows halve when a counter reaches 7, so a counter is 3 bits. Of 3 / 7 / 15 / 31 / 127,
  7 was best: up to 1.1 points above 31 at d=8, and 40% smaller.
- **Sizes.** The vote tables are unbounded: 70k–275k rows per keyed table, 17.9 MB (OLMoE) and 21.2 MB
  (DeepSeek) per lookahead at d=1 and 9.5 / 14.9 MB at d=8, at 3 bits per counter and ignoring key
  storage. The early-layer tables add 0.5 / 0.3 MB at d=1 and 4.2 / 2.8 MB at d=8. The combiner is 576
  numbers per layer. The corrector, when on, is ~4.3k numbers per layer (~0.3–0.45 MB per lookahead at 32
  bits). For bounded versions see the next section.

## Bounded tables, TAGE-SC / ITTAGE variants and predictor latency (2026-11-21)

**Status: scratch experiments. None of the code or result files below is in the repo, and the repo default
is unchanged.** All rows are combined with the raw heuristic through the per-expert combiner and scored on
the layers T ≥ d, like the default. Sizes include the dense pairwise tables but not the combiner.

**1. The ladder can match the vote tables.** Three changes do it, in order of effect: more room than
64 KB; a 2-bit confidence counter on each stored expert instead of one per entry; and every tier learning
on every lookup and feeding the combiner, instead of longest match. Cross-token tiers (previous token,
token + previous token) add a further 0.1–0.5 points. The result keeps tags, bounded direct-mapped tables
and stored expert sets, but it no longer selects by longest match.

| recall@k, raw heuristic + tables              | size        | OLMoE d = 1 / 2 / 4 / 8       | DeepSeek d = 1 / 2 / 4 / 8    |
|-----------------------------------------------|-------------|-------------------------------|-------------------------------|
| ladder as in the repo                         | 0.1 MB      | 0.868 / 0.836 / 0.796 / 0.757 | 0.826 / 0.770 / 0.698 / 0.618 |
| pairwise tables only, no tagged tables        | 0.05–0.08 MB| 0.853 / 0.813 / 0.761 / 0.682 | 0.821 / 0.759 / 0.678 / 0.580 |
| counter-set tables, every tier votes          | 0.1 MB      | 0.873 / 0.843 / 0.807 / 0.770 | 0.826 / 0.770 / 0.699 / 0.621 |
| same                                          | 0.3 MB      | 0.877 / 0.849 / 0.817 / 0.783 | 0.829 / 0.776 / 0.710 / 0.637 |
| same                                          | 1.1 MB      | 0.879 / 0.853 / 0.821 / 0.789 | 0.831 / 0.780 / 0.716 / 0.646 |
| same                                          | about 3 MB  | 0.881 / 0.855 / 0.824 / 0.793 | 0.832 / 0.782 / 0.719 / 0.651 |
| same, unbounded                               | 5–10 MB     | 0.882 / 0.857 / 0.827 / 0.795 | 0.833 / 0.783 / 0.722 / 0.654 |
| vote-table rows in tagged tables              | 0.1 MB      | 0.869 / 0.837 / 0.799 / 0.761 | 0.824 / 0.766 / 0.691 / 0.606 |
| same                                          | 1.1 MB      | 0.880 / 0.854 / 0.823 / 0.792 | 0.832 / 0.780 / 0.715 / 0.646 |
| same                                          | 4 MB        | 0.882 / 0.856 / 0.826 / 0.796 | 0.833 / 0.783 / 0.721 / 0.654 |
| **vote tables, repo default (unbounded)**     | 18 / 21 MB  | 0.882 / 0.856 / 0.826 / 0.796 | 0.833 / 0.783 / 0.722 / 0.655 |

- **About 1 MB is within 0.9 points of the unbounded vote tables at every lookahead** (within 0.3 at
  d ≤ 2), **and 3–4 MB within 0.4.** This answers the open question of whether the vote tables can be
  bounded: they can, either as counter-set entries or as full rows behind tags.
- **Below about 0.3 MB the counter-set entries are the better use of bits** (0.770 vs 0.761 on OLMoE and
  0.621 vs 0.606 on DeepSeek at d=8 and 0.1 MB); from 1 MB full rows are equal or up to 0.3 points ahead.
- **At prefetch-2k the k-slot entries trail** the vote tables by about 0.8 points at d=8 (0.927 vs 0.935,
  0.819 vs 0.827, unbounded). Entries with 2k slots close that (0.934, 0.826) at about 70% of the bits of
  a full row.
- **A 0.1 MB table costs 0.6–3.4 points** against the unbounded tables (about 1 at d=1, about 3 at d=8),
  and no tier mix or budget split tried at 64 KB or 256 KB changed that by more than 0.3 points. The best
  small mix is token, token + top-1, token + top-2 and token + previous token. Even 64 KB of tagged tables
  adds 9 points on OLMoE and 4 on DeepSeek at d=8 over the pairwise tables alone.
- Not helpful: showing the combiner every matching tier while keeping the repo ladder's allocation rule
  (0.866 / 0.833 / 0.793 / 0.751 on OLMoE).

**2. TAGE-SC and ITTAGE ideas, keeping the longest-match chain.**

| recall@k, raw heuristic + tables                 | size          | OLMoE d = 1 / 2 / 4 / 8       | DeepSeek d = 1 / 2 / 4 / 8    |
|--------------------------------------------------|---------------|-------------------------------|-------------------------------|
| ladder as in the repo                            | 0.1 MB        | 0.868 / 0.836 / 0.796 / 0.757 | 0.826 / 0.770 / 0.698 / 0.618 |
| ladder + both corrector tables                   | 0.3–0.5 MB    | 0.869 / 0.839 / 0.801 / 0.762 | 0.827 / 0.771 / 0.701 / 0.623 |
| ITTAGE-style chain                               | 0.1 MB        | 0.872 / 0.842 / 0.805 / 0.769 | 0.827 / 0.771 / 0.700 / 0.622 |
| ITTAGE-style chain                               | 1.1 MB        | 0.877 / 0.849 / 0.816 / 0.782 | 0.831 / 0.778 / 0.712 / 0.640 |
| ITTAGE-style chain + both corrector tables       | 1.3–1.5 MB    | 0.878 / 0.851 / 0.820 / 0.787 | 0.831 / 0.780 / 0.715 / 0.646 |
| vote tables, repo default                        | 18 / 21 MB    | 0.882 / 0.856 / 0.826 / 0.796 | 0.833 / 0.783 / 0.722 / 0.655 |
| vote tables + local-history table (4 tokens)     | 18 / 21 MB    | 0.882 / 0.857 / 0.828 / 0.798 | 0.833 / 0.784 / 0.723 / 0.659 |
| vote tables + repo ladder                        | 18 / 21 MB    | 0.882 / 0.857 / 0.827 / 0.798 | 0.833 / 0.784 / 0.723 / 0.657 |
| vote tables + ITTAGE chain + both corrector tables | 19 / 23 MB  | 0.884 / 0.859 / 0.832 / 0.803 | 0.832 / 0.785 / 0.726 / 0.663 |

- **ITTAGE-style chain:** the repo ladder's selection, allocation and useful bits, but each stored expert
  has its own 2-bit confidence and the combiner sees the provider and the alternate. Unlike the repo
  ladder it gains from more room, up to about 1 MB and no further.
- **Corrector tables (the "SC" of TAGE-SC):** one counter table indexed by (layer, expert, the provider's
  confidence in that expert, provider tier) and one indexed by (layer, expert, whether the expert was used
  at this layer by each of the last 8 tokens). Each adds up to 0.4 points on the repo ladder; together
  they add 0.1–0.6 on the ITTAGE chain. With local history, 4 tokens does as well as 8 or 12.
- **Nothing here beats the vote tables by more than 0.8 points.** The summed vote tables are already the
  corrector of TAGE-SC in its full form; adding a longest-match chain to them is worth 0.0–0.2 points with
  the repo ladder, and between −0.1 and +0.8 with the ITTAGE chain and both corrector tables.
- Allocating in every longer tier on a miss, as later TAGE versions do, is worth about 0.1 points. No
  analogue of the loop predictor was tried.
- The ITTAGE chain with both corrector tables and the counter-set tables of part 1 score the same at about
  1 MB, so the choice between them is a matter of presentation.

**3. Predictor latency.** A C stand-in for one prediction plus one update (7 row reads at unpredictable
addresses, the per-expert weighted sum, top-8 selection, counter increments), on one core of a Xeon Gold
6418H:

| table size        | 64 KB – 1 MB | 20 MB  | 100 MB | 1 GB   |
|-------------------|--------------|--------|--------|--------|
| per (token, layer)| 1.0 µs       | 1.5 µs | 1.7 µs | 2.0 µs |

One layer takes about 1 ms of compute on the A6000, so the predictor is 0.1–0.2% of a layer at any of
these sizes, and table size is not a latency constraint. Not included: computing the heuristic (one
router matrix-vector product, common to Fate and HOBBIT) and moving each layer's router choice from the
GPU to the host. The Python prototype is far slower and was not timed.

## What this says about the pitch's three experiments

- **01 Horizon sweep:** done for d = 1, 2, 4, 8 and next-token. Heuristic decays ~5 points per doubling
  of distance; history tables decay ~1–2 points. With the pairwise table alone the crossover is at d ≈ 4
  on OLMoE and not reached by d = 8 on DeepSeek; with the ladder tables it moves to d ≈ 2 on OLMoE and
  to between d = 4 and d = 8 on DeepSeek.
- **02 Pick the right history:** same-token earlier-layer experts (pairwise) > token id (hashed) >
  previous-token same-layer experts > global frequency, at every horizon. Combining several lengths of
  that history with the token id (TAGE) beats any one of them. A tournament chooser between
  pairwise and token-id did not beat pairwise alone (the chooser needs a better confidence signal, or the
  two should be fused by summing votes rather than selecting one).
  What matters in the key is specificity, not history length: one layer of history at graded specificity
  (the ladder) beats 1 / 2 / 4 layers of history by 2–3 points, and an 8-layer tier adds nothing. The
  token id is the most valuable key component (removing it everywhere costs 6 points at d=1) and the
  layer is indispensable (expert ids are per-layer). Summing evidence per expert rather than selecting a
  source is what the combiner does, and it is where the pairwise votes earn their keep (1.2 points at d=8).
- **03 Two-level prefetching:** the data already motivates it: use the heuristic for RAM→GPU at d=1–2
  (82–96%), use history for SSD→RAM at d=4–8 (81–85% with 2k candidates), where the heuristic is 65–83%.
  The combiner does both with one ranking and learns the handover per layer: for the current default on
  OLMoE, 0.88 / 0.86 at d = 1 / 2 (0.99 / 0.98 with 2k) and 0.83 / 0.80 at d = 4 / 8 (0.96 / 0.94 with 2k). Lead time is the
  reason the long horizon matters: one OLMoE layer computes in ~1 ms, an expert takes ~0.5 ms over PCIe
  and ~4 ms from NVMe, so a d=1 prediction can hide about two RAM→GPU transfers and no SSD read at all.

## Caveats

- Two models, both 64 routed experts. Mixtral (8 experts, top-2) is the remaining pitch target.
- The table geometry has now been explored (tiers, sizes, tag bits, key contents), but the combiner is one
  untuned configuration: fixed learning rates, no tuning of the TAGE reset period, one heuristic scaling
  for all horizons.
- The vote tables in the repo have unbounded rows (18–21 MB per lookahead at this trace size, and growing
  with the trace), so the default's numbers are a ceiling for that design, not a result at a fixed budget.
  The 2026-11-21 scratch experiments put a bounded version of about 1 MB within 0.9 points of it, but that
  version is not in the repo. The 64 KB budget is borrowed from CPU predictors and is not needed here: a
  C stand-in for the lookup takes 1–2 µs per layer at any size up to 1 GB, against about 1 ms of compute
  per layer. That figure excludes the heuristic and the GPU-to-host transfer of each layer's router
  choice, and no real implementation has been timed.
- The corrector and the cross-token tables adapt to the current sequence; the traces run one sequence at a
  time, so interleaved or batched requests are untested.
- The ladder layout, the vote tables and the combiner's inputs were chosen on the same six traces they are scored on
  (~52k and ~31k tokens). Everything is online predict-then-update, so no label leaks, but the design
  choices are fitted to these workloads; a held-out workload or model has not been tried.
- The tables are still warming at this trace size: recall rises with how often a token has been seen
  (0.62 on first sight to 0.76 after hundreds; OLMoE d=1, measured on the original tables), so longer
  runs should score higher.
- Stated sizes are optimistic in two small ways: the base table counts 4 bits per counter although the
  counters saturate at 31 (5 bits, so 40 KB rather than 32 KB on OLMoE), and the key hash is stronger
  than a hardware predictor would use.
- The cost model ignores compute overlap, lead time, link queuing and GPU cache capacity, so its speedups
  are upper bounds; the real simulator replaces it.
- Greedy decode on a base model; chat/instruct models and sampling untested.

## Next steps (ordered)

1. Put the combiner's ranking into a timing-aware two-tier replay (SSD→RAM at d=4–8, RAM→GPU at d=1)
   with a GPU cache, link queuing and lead time, and measure combined hit rate, stall time and bandwidth
   per tier. This is the test of whether the recall gains turn into speedup.
2. Move a bounded table design into the repo as a `--history` option (about 1 MB: counter-set entries or
   tagged vote rows, both measured in scratch on 2026-11-21), and time a real implementation of the
   predictor, including the heuristic and the GPU-to-host step.
3. Go beyond horizon 8, where only the tables can predict (the first d layers of each token are now
   predicted and scored; see the headline).
4. Use the combiner's scores as probabilities to fetch a variable number of experts per lookup, and
   measure recall per expert fetched against the fixed k and 2k policies.
5. Validate on data the design has not seen: a held-out workload, longer traces, interleaved sequences,
   and Mixtral-8x7B (8 experts, top-2).
6. Build the GPU/RAM/SSD replay simulator on the trace format already in `traces/`.
