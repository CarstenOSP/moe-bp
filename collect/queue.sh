#!/bin/bash
# GPU job queue: runs the lines of traces/jobs.txt one at a time (first line first), so collection and timed
# runs never overlap on the GPU. Lines can be appended or reordered while it runs.
#
#   collect/queue.sh                                           in a terminal, or detached from the session:
#   setsid nohup collect/queue.sh > /dev/null 2>&1 &
#
# Activate the Python environment first. Results and logs go to $MOE_BP_RESULTS (default results/run).
# `touch traces/HOLD` holds the queue before the next job; it stops when traces/QUEUE_EXIT exists and the job
# file is empty.
cd "$(dirname "$0")/.."
export MOE_BP_RESULTS="${MOE_BP_RESULTS:-results/run}"
mkdir -p "$MOE_BP_RESULTS" traces
J=traces/jobs.txt
Q="$MOE_BP_RESULTS/queue.log"
while true; do
  while [ -f traces/HOLD ] || pgrep -f "python (collect/collect_traces|runtime/run|runtime/profile_compute|runtime/selfcheck|eval/|baselines/)" > /dev/null; do sleep 5; done
  line=$(head -n 1 $J 2>/dev/null)
  if [ -z "$line" ]; then [ -f traces/QUEUE_EXIT ] && exit 0; sleep 10; continue; fi
  sed -i '1d' $J
  echo "$(date +%T) START $line" >> "$Q"
  bash -c "$line" >> "$Q" 2>&1
  echo "$(date +%T) DONE ($?) $line" >> "$Q"
done
