#!/bin/bash
# Real-GPU numbers for the "av" suite (eval/configs.py) on one exclusive Zaratan H100 node.
# Per model: download, collect the train and promoe traces on this GPU, build the warmed table predictions,
# then the timed runs. Nothing else. Results land in <repo>/results/h100/ after every model.
#
#   cd ~/moe/moe-bp && sbatch collect/zaratan_avenues.sbatch                      # compute nodes have internet
#   sbatch --export=ALL,STAGE=push collect/zaratan_avenues.sbatch                # they do not: push the HF cache, see below
#   sbatch --time=08:00:00 --export=ALL,RATES="0.25 0.125 0.5" collect/zaratan_avenues.sbatch   # cache-rate sweep
#   sbatch --export=ALL,MODELS="qwen3-30b" collect/zaratan_avenues.sbatch         # a subset of the models
#   sbatch --time=06:00:00 --export=ALL,BASELINES=1 collect/zaratan_avenues.sbatch   # also Fate, HOBBIT and ProMoE (see below)
#   sbatch --time=12:00:00 --export=ALL,RATES="0.25 0.125 0.5",BASELINES=1 collect/zaratan_avenues.sbatch   # everything
#
# All four models fit whole on an 80 GB H100, and then nothing is ever fetched. A rate is the share of experts kept
# on the GPU; the rest stay in host memory and are fetched on demand or by the predictor. RATES are run in the
# order given, every model at the first rate before any model at the second, so a sweep cannot cost the first rate.
# BASELINES=1 adds, after the first rate and before the others, a run of suite e2 restricted to LRU, this
# repository's versions of Fate, HOBBIT and ProMoE (their predictor in this cache, and with their own cache policy)
# and the frozen design. For ProMoE the collectors also store hidden states and baselines/build.py trains its MLPs.
# Repeats: 3 for the avenue runs at the first rate, 2 for later rates and the baselines (REPEATS, REPEATS_REST).
#
# Without Slurm, on any machine with the environment active (results go to results/<NAME>/, work files to WORK):
#   NAME=a6000 WORK=/data/$USER/avenues RATES="0.25 0.125 0.5" BASELINES=1 \
#     setsid nohup bash collect/zaratan_avenues.sbatch > avenues.out 2>&1 &
# Every GPU of the machine is used for collection (NGPU to use fewer), GPU 0 for the timed runs. The machine has to
# be idle. A rerun in the same WORK keeps the traces that are already there.
#
# STAGE=push: the job waits for /tmp/$USER-<jobid>/MODELS_READY. From a login node, once the job runs:
#   rsync -a <your HF cache>/ <node>:/tmp/$USER-<jobid>/hf/ && ssh <node> touch /tmp/$USER-<jobid>/MODELS_READY
#
#SBATCH -A cmsc828-class
#SBATCH --job-name=avenues
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gpus=h100:4
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=05:00:00
#SBATCH --output=avenues-%j.out

if [ -n "$SLURM_JOB_ID" ]; then               # Zaratan
  source /etc/profile
  source ~/moe/miniforge/bin/activate moe-bp
  module load gcc 2>/dev/null || true        # predictors/fastpred.c is compiled on this node (-march=native)
  NAME=${NAME:-h100}; T=/tmp/$USER-$SLURM_JOB_ID; H=${SLURM_SUBMIT_DIR:-$HOME/moe/moe-bp}
else                                          # any other machine: the environment is the one already active
  NAME=${NAME:-local}; T=${WORK:-/tmp/$USER-avenues}; H=$PWD
fi
[ -f "$H/runtime/run.py" ] || { echo "start from the repository root (got $H)"; exit 1; }
mkdir -p $T && chmod 700 $T
rsync -a --exclude .git --exclude results --exclude traces --exclude '*.so' $H/ $T/moe-bp/ && cd $T/moe-bp || exit 1
[ -z "$SLURM_JOB_ID" ] || export HF_HOME=$T/hf        # node-local; elsewhere the machine's own Hugging Face cache
export MOE_BP_RESULTS=results/$NAME PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
R=$T/moe-bp/results/$NAME; mkdir -p $R traces
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
save() { mkdir -p $H/results/$NAME && rsync -a $R/ $H/results/$NAME/; }      # logs and JSON only; traces stay in the work dir
trap save EXIT TERM
say() { echo "[$(date +%H:%M:%S)] $*"; }

declare -A ID=([olmoe-instruct]=allenai/OLMoE-1B-7B-0924-Instruct [qwen1.5-moe]=Qwen/Qwen1.5-MoE-A2.7B-Chat
  [dsv2-lite-chat]=deepseek-ai/DeepSeek-V2-Lite-Chat [qwen3-30b]=Qwen/Qwen3-30B-A3B-Instruct-2507)
MODELS=${MODELS:-"olmoe-instruct qwen1.5-moe dsv2-lite-chat qwen3-30b"}
RATES=${RATES:-0.25}
REPEATS=${REPEATS:-3}              # avenue runs at the first rate
REPEATS_REST=${REPEATS_REST:-2}    # later rates of a sweep, and the baselines
say "node $(hostname)  work dir $T  results $H/results/$NAME  GPUs $NGPU  models: $MODELS  cache rates: $RATES"; nvidia-smi -L

# ---- models and prompt sources onto /tmp
if [ "${STAGE:-download}" = push ]; then
  say "waiting for $T/MODELS_READY"; until [ -f $T/MODELS_READY ]; do sleep 10; done
  export HF_HUB_OFFLINE=1
fi
# one process fetches the prompt files first: the parallel collectors below would race on traces/sharegpt_first_turns.json
python -c "import sys; sys.path.insert(0,'eval'); import protocol; [protocol.texts(d) for d in ('sharegpt','chatgpt','alpaca','gsm8k','humaneval')]" \
  > $R/prompts.log 2>&1 || say "FAILED prompt sources (see prompts.log)"

# ---- phase A, not timed: one model at a time on each GPU, the GPUs in parallel
prep() { local g=$1 m=$2 short=${ID[$2]##*/}
  if [ "${STAGE:-download}" != push ]; then
    python -c "from huggingface_hub import snapshot_download; snapshot_download('${ID[$m]}')" > $R/download_$m.log 2>&1 || say "FAILED download $m"
  fi
  for s in train promoe; do
    if [ -s traces/${short}__$s.npz ] && { [ -z "$BASELINES" ] || [ -s traces/hidden/${short}__$s.f16 ]; }; then say "kept trace $m $s"; continue; fi
    CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=24 python collect/collect_traces.py --model $m --set $s ${BASELINES:+--save-hidden} > $R/collect_${m}__$s.log 2>&1 \
      && say "collected $m $s" || say "FAILED collect $m $s"
  done; }
rm -rf $T/claim; mkdir -p $T/claim
worker() { local m; for m in $(echo $MODELS | tr ' ' '\n' | tac); do     # largest first; mkdir is the claim
  mkdir $T/claim/$m 2>/dev/null && prep $1 $m; done; }
for g in $(seq 0 $((NGPU - 1))); do worker $g & done; wait
for m in $MODELS; do                         # one at a time: the first call compiles the C library
  python predictors/fast.py --model $m --warm train --score promoe --dump > $R/predictions_$m.log 2>&1 \
    && say "predictions $m" || say "FAILED predictions $m (its table rows will be skipped)"
  [ -z "$BASELINES" ] || { CUDA_VISIBLE_DEVICES=0 python baselines/build.py --model $m --device cuda:0 --sets promoe --mlp-horizons 1 2 > $R/baselines_$m.log 2>&1 \
    && say "baseline predictors $m" || say "FAILED baseline predictors $m (its ProMoE rows will be skipped)"; }
done; save

# ---- phase B, timed: strictly one at a time, nothing else running on the node
first=1
for r in $RATES; do
  tag=${NAME}_r$(awk "BEGIN{printf \"%03d\", $r * 1000}")          # 0.25 -> <NAME>_r250
  [ -n "$first" ] && n=$REPEATS || n=$REPEATS_REST; first=
  for m in $MODELS; do
    log=$R/run_${m}__promoe__av_$tag.log
    CUDA_VISIBLE_DEVICES=0 python runtime/run.py --model $m --set promoe --suite av --stride 10 --limit 10 --out-cap 48 --repeats $n \
      --rate $r --tag $tag > $log 2>&1 && say "ran $m at rate $r" || say "FAILED run $m at rate $r"
    grep -E "^model=|  rep |skipped|WARNING|saved|Error" $log | cut -c1-200
    save
  done
  if [ -n "$BASELINES" ]; then BASELINES=      # once, at the first rate
    for m in $MODELS; do
      log=$R/run_${m}__promoe__e2_$tag.log
      CUDA_VISIBLE_DEVICES=0 python runtime/run.py --model $m --set promoe --suite e2 --only lru fate hobbit promoe fate-paper hobbit-paper promoe-paper ours \
        --stride 10 --limit 10 --out-cap 48 --repeats $REPEATS_REST --rate $r --tag $tag > $log 2>&1 && say "ran baselines $m at rate $r" || say "FAILED baselines $m at rate $r"
      grep -E "^model=|  rep |skipped|WARNING|saved|Error" $log | cut -c1-200
      save
    done
  fi
done
say done
