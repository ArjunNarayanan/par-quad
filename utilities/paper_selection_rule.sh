#!/bin/bash
# The regularity-first rows of the selection-rule table (curved appendix): the 96 in-distribution
# straight-sided domains under the paper's evaluation procedure, except that the answer is the
# usable candidate nearest par (`-select regularity`) instead of the best-quality one.
# One process per suite, unchunked; rollout seeds 0-2.
#
#   utilities/paper_selection_rule.sh <label> <config> <checkpoint>
#   SEEDS="0" utilities/paper_selection_rule.sh ...   runs only the seeds listed
# Output: out/procedure-regsel/<label>/seed<k>.<suite>.json. The quality-first rows are
# out/paper/<tag>/ (paper_score_queue.sh) and out/procedure/<label>/ (paper_procedure.sh).
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
LABEL=$1; CFG=$2; CK=$3; O=out/procedure-regsel/$LABEL; mkdir -p "$O"
P="-max_steps_factor 6 -repair_rounds 3 -repair_bar 0.3 -repair_budget 50 -select regularity"
for seed in ${SEEDS:-0 1 2}; do
  for s in straight straight-holes polycube polycube-holes; do
    venv/bin/python utilities/score_parallel.py -config "$CFG" -checkpoint "$CK" -suite $s -n 24 -chunks 1 \
        -out "$O/seed$seed.$s.json" -- $P -rollout_seed $seed >> "$O/log" 2>> "$O/err" &
  done
  wait
done
