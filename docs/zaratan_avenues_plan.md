# Real-run numbers for the avenues variants on Zaratan H100s

Goal: measured decode speed of the "avenues" variants (protect-only, tapered fetch) on a real GPU, on chat
models only. No replay, no validation against replay: the job produces measured numbers and nothing else.

Status: the code is written and on branch `zaratan-avenues`. The job has not been run.

## Scope

Run order as listed; Qwen3 is last.

| # | Model | Short name | Layers x experts, active | Expert | Loader |
|---|---|---|---|---|---|
| 1 | `allenai/OLMoE-1B-7B-0924-Instruct` | `olmoe-instruct` | 16 x 64, 8 | 12.6 MB | Regular (same class as OLMoE) |
| 2 | `Qwen/Qwen1.5-MoE-A2.7B-Chat` | `qwen1.5-moe` | 24 x 60, 4 | 17.3 MB | Regular, already run |
| 3 | `deepseek-ai/DeepSeek-V2-Lite-Chat` | `dsv2-lite-chat` | 26 x 64, 6 | 17.3 MB | Regular, already run |
| 4 | `Qwen/Qwen3-30B-A3B-Instruct-2507` | `qwen3-30b` | 48 x 128, 8 | 9.4 MB | Regular layout |

- Cache: 25% of each model's experts on the GPU (`--rate 0.25`; `RATES` in the job script, which also takes a list for a sweep). A limit is
  required: all four models fit whole on an 80 GB H100, and then nothing is fetched after first use, so
  there is nothing for a prefetcher to do. The limit is a share of the model, not a GB figure copied from
  the 4090.
- Prompt set for all: `promoe` (chat template), 10 prompts (`--stride 10 --limit 10`), 48 output tokens,
  3 repeats. Tables are warmed on `train`.
- Qwen3 and the predictor: 128 experts is exactly the compiled limit (`MAXE 128` in
  `predictors/fastpred.c`). The frozen table size is spread over 48 layers, so each layer gets fewer rows
  than on the other models; lower accuracy there would be a result, not a bug.
- Configurations (suite `av`, 8 per model): LRU; ours d=1; frozen design (d=1,8); d=8 protects only;
  d=8 and 16 protect only; tapered fetch with the rest protected; perfect d=1; perfect d=1 and 8.
- Traces are collected on Zaratan (a trace from another GPU does not match token for token).

## Zaratan facts this plan relies on

From the course guide and hpcc.umd.edu (checked 2026-12-10):

- H100 nodes: 8 nodes, each 4 x H100 80 GB, 96 cores (dual Xeon 8468), 512 GiB RAM, 12 TB local `/tmp`.
- Jobs: Slurm, `-A cmsc828-class`, `--partition=gpu`, `--gpus=h100:N`. Nodes are shared between jobs
  unless `--exclusive` is given.
- Cost: 144 SU/hour per H100 plus 1 SU/hour per core. An exclusive H100 node is 672 SU/hour.
  The class allocation is 50 kSU, shared by the whole class.

## Storage: where things can live

Scratch is full, and SHELL cannot replace it: Zaratan's storage page says "The SHELL storage tier is not
accessible from the compute nodes". A job therefore cannot read models from SHELL or write results to it.

| Place | Visible from compute nodes | Use here |
|---|---|---|
| Home (10 GB soft quota) | Yes | Python environment (6.3 GB on the 4090 box), repo (0.3 GB), final results (MBs) |
| Node-local `/tmp` (12 TB on H100 nodes) | Only that node; deleted when the job ends | Everything the job works on: models (135 GB), traces, working copy |
| SHELL (1 TB, login nodes only, needs AFS token: `renew`) | No | Staging for model downloads if compute nodes have no internet |
| Scratch | Yes | Not used (no space) |

How the 135 GB of models reach `/tmp` depends on one thing the docs do not say, so test it first (step 2):

- Path A, compute nodes have internet: each model is downloaded inside the job, straight to `/tmp`.
  SHELL is not used at all.
- Path B, no internet: download to SHELL on a login node beforehand; when the job starts, push from the
  login node to the node's `/tmp` over ssh. This needs ssh access to a node where your job is running.
- Neither works: the plan is blocked until scratch space is freed. Ask the instructor.

Traces live only in `/tmp` and are gone when the job ends. Nothing later needs them.

## Step 1. Code (done, on the 4090 box)

- `runtime/engine.py`: per-lead fetch and protect counts in `Engine.prefetch`, off by default.
- `eval/configs.py`: suite `av`. `runtime/offload.py`, `runtime/run.py`, `analysis/sim.py`: pass the counts through.
- `eval/protocol.py`: `olmoe-instruct` and `qwen3-30b` in `EXTRA_MODELS`; one-line lookups elsewhere.
- `collect/zaratan_avenues.sbatch`: the job. `analysis/plot_avenues.py --real`: the figure.

Everything is on branch `zaratan-avenues`.

## Step 2. Zaratan login node

```bash
ssh <directory-id>@login.zaratan.umd.edu
sbalance                    # cmsc828-class and its remaining SUs
home_quota                  # this plan needs about 7.5 GB of the 10 GB

# one 5-minute job on a real H100 node answers the open questions (about 12 SU)
sbatch -A cmsc828-class -p gpu --gpus=h100:1 -c 4 -t 5 -o ~/probe.out --wrap \
  'nvidia-smi; curl -sI -m 10 https://huggingface.co | head -1; df -h /tmp; ls /afs/shell.umd.edu 2>&1 | head -2; module avail python gcc 2>&1 | tail -20'
```

Read `~/probe.out`:
- driver version -> which CUDA wheel to install below;
- an `HTTP/... 200` line -> Path A; a timeout -> Path B;
- `/tmp` size, and that `/afs/shell.umd.edu` is indeed missing.

```bash
mkdir -p ~/moe && cd ~/moe
curl -LO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p ~/moe/miniforge && rm Miniforge3-Linux-x86_64.sh
source ~/moe/miniforge/bin/activate && conda create -y -n moe-bp python=3.12 && conda activate moe-bp
git clone git@github.com:CarstenOSP/moe-bp.git && cd moe-bp && git checkout zaratan-avenues
pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # tag from the probe
pip install --no-cache-dir -r env/requirements.txt
conda clean -a -y && home_quota
mkdir -p results/h100
```

If the driver does not support CUDA 13, install the newest tag it does support. That is safe here because
the traces are collected with the same build.

Path B only, stage the models in SHELL (no SUs, login node):

```bash
renew                                                  # AFS token; expires after 8-24 hours
S=/afs/shell.umd.edu/project/cmsc828/user/$USER/moe    # confirm the project path with ls
mkdir -p $S/hf && export HF_HOME=$S/hf
for id in allenai/OLMoE-1B-7B-0924-Instruct Qwen/Qwen1.5-MoE-A2.7B-Chat deepseek-ai/DeepSeek-V2-Lite-Chat \
          Qwen/Qwen3-30B-A3B-Instruct-2507; do hf download $id; done    # 135 GB
python -c "import sys; sys.path.insert(0,'eval'); import protocol; [protocol.texts(d) for d in ('sharegpt','chatgpt','alpaca','gsm8k','humaneval')]"
```

## Step 3. One exclusive job on one H100 node

The script is [collect/zaratan_avenues.sbatch](../collect/zaratan_avenues.sbatch). From `~/moe/moe-bp`:

```bash
sbatch collect/zaratan_avenues.sbatch                             # Path A
sbatch --export=ALL,STAGE=push collect/zaratan_avenues.sbatch     # Path B
sbatch --time=12:00:00 --export=ALL,RATES="0.25 0.125 0.5",BASELINES=1 collect/zaratan_avenues.sbatch   # everything
```

Options (combine freely in `--export=ALL,...`):
- `RATES="0.25 0.125 0.5"`: cache-rate sweep. Every model runs at the first rate before any at the second.
- `BASELINES=1`: after the first rate's avenue runs, a run of suite `e2` restricted to LRU, this repository's
  versions of Fate, HOBBIT and ProMoE (each in this cache and with its own cache policy) and the frozen
  design. For ProMoE the collectors also store hidden states and `baselines/build.py` trains its predictor.
- `REPEATS` (default 3): avenue runs at the first rate. `REPEATS_REST` (default 2): later rates and baselines.
- `MODELS="..."`: a subset of the models.

Path B push, from a login node once the job is running (`squeue -u $USER` shows the node; the job's
output file prints the directory):

```bash
renew
rsync -a --info=progress2 /afs/shell.umd.edu/project/cmsc828/user/$USER/moe/hf/ <node>:/tmp/$USER-<jobid>/hf/
ssh <node> touch /tmp/$USER-<jobid>/MODELS_READY
```

The node is billed at 672 SU/hour while this copy runs, so start it the moment the job starts.

What the job does:
- Phase A, not timed, one model per GPU in parallel: download, collect the `train` and `promoe` traces.
  Then the warmed table predictions for each model.
- Phase B, timed, one model at a time on GPU 0 with nothing else running: suite `av`.
- Results are copied to `results/h100/` in the repository after every model, so a failure or the time
  limit loses at most the model in progress. A failed step is reported in the output file and the job
  moves on.
- Monitor with `squeue -u $USER` and `tail -f avenues-<jobid>.out`; cancel with `scancel <jobid>`.

## Step 4. What to check

`results/h100/run_<name>__promoe__av_h100_r250.log` (and `..__e2_h100_r250.log` with `BASELINES=1`): every `rep` line ends `identical=True trace-mismatch=0`,
and no row says `skipped` (a skipped row means the predictions for that model were not built; see
`predictions_<name>.log`). Do not report a model that shows a mismatch.

## Step 5. Results and figure

```bash
cd ~/moe/moe-bp && git add results/h100 && git commit -m "Avenues variants measured on Zaratan H100" && git push
# then, on any machine with the repository:
MOE_BP_RESULTS=results/h100 python analysis/plot_avenues.py --real     # docs/figures/avenues_real_h100_r250.{pdf,png}; --tag h100_r125 for another rate
```

The figure script also prints every number in the figure, with the repeats.

## Time and cost

Estimates scaled from the speeds measured on the RTX 4090 at these cache rates. The low end assumes the
H100 node's host-to-GPU link is twice as fast as the 4090's 12 GB/s, the high end that it is the same.
Nothing has been timed on an H100.

| Step, in the order the job runs it | Estimate | Running total |
|---|---|---|
| Download, traces, predictions (four models in parallel) | 1.5 to 2 h | 1.5 to 2 h |
| Avenues at 25%, 3 repeats | 1.5 to 2.5 h | 3 to 4.5 h |
| `BASELINES=1`: Fate, HOBBIT, ProMoE at 25%, 2 repeats | 1 to 1.7 h | 4 to 6.2 h |
| Sweep: avenues at 12.5%, 2 repeats | 1.2 to 2 h | 5.2 to 8.2 h |
| Sweep: avenues at 50%, 2 repeats | 0.7 to 1 h | 6 to 9 h |

- Qwen3 is about 40% of every timed step.
- Cost: 672 SU/hour, so about 2 to 3 kSU for the default job and 4 to 6 kSU for everything (the class
  allocation is 50 kSU, shared).
- Results are saved after every model, so the job can be cancelled (`scancel`) once enough has landed.
- Queue wait for an exclusive H100 node: unknown. Step 2: about 30 min; Path B adds the 135 GB download.
- Home: about 7 GB; SHELL (Path B only) 135 GB.

## If something goes wrong

- One model fails: the others are unaffected. Rerun it alone with
  `sbatch --export=ALL,MODELS="qwen3-30b" collect/zaratan_avenues.sbatch`.
- Short on time or SUs: `MODELS="olmoe-instruct qwen1.5-moe dsv2-lite-chat"` is roughly half the job.
- Gains are near zero everywhere: the cache is too generous for the model; rerun with `RATES=0.125`.
- No internet on compute nodes and no ssh to them: blocked until scratch space is available.
