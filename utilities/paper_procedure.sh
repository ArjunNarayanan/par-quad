#!/bin/bash
# Table 2 (curved boundaries, 8-24 corners) and the straight-sided quality-first row of the
# selection-rule table for one checkpoint, under the paper's evaluation procedure: best of 5,
# 6x move budget, split-and-continue repair (3 rounds below quality 0.3, capped at 50 moves).
# curved and curved-holes: 48 domains each, arcs split to under 45 degrees, 8 chunks.
# straight, straight-holes, polycube, polycube-holes: 24 domains each, 4 chunks.
# Rollout seeds 0-5; the seed-0 pass also saves the selected meshes (curved_table2.py reads them).
# A seed's six suites run at once, 32 processes in all, each on one thread.
#
#   utilities/paper_procedure.sh <label> <config> <checkpoint>
#   SEEDS="0" utilities/paper_procedure.sh ...   runs only the seeds listed
# Output: out/procedure/<label>/seed<k>.<suite>.json, meshes under seed0-meshes/.
# Rollout randomness is per chunk, so keep the chunk counts to compare with the paper's records.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
LABEL=$1; CFG=$2; CK=$3; O=out/procedure/$LABEL; mkdir -p "$O"
P="-max_steps_factor 6 -repair_rounds 3 -repair_bar 0.3 -repair_budget 50"
for seed in ${SEEDS:-0 1 2 3 4 5}; do
  save=""; [ "$seed" = 0 ] && save="-save_meshes $O/seed0-meshes"
  for s in curved curved-holes; do
    venv/bin/python utilities/score_parallel.py -config "$CFG" -checkpoint "$CK" -suite $s -n 48 -densify 45 \
        -chunks 8 -out "$O/seed$seed.$s.json" -- $P -rollout_seed $seed $save >> "$O/log" 2>> "$O/err" &
  done
  for s in straight straight-holes polycube polycube-holes; do
    venv/bin/python utilities/score_parallel.py -config "$CFG" -checkpoint "$CK" -suite $s -n 24 \
        -chunks 4 -out "$O/seed$seed.$s.json" -- $P -rollout_seed $seed $save >> "$O/log" 2>> "$O/err" &
  done
  wait
done
