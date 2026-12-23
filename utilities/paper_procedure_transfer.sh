#!/bin/bash
# The larger curved domains (25-50 corners) of the curved appendix for one checkpoint:
# curved-transfer and curved-holes-transfer, 48 domains each, arcs split to under 45 degrees,
# under the paper's evaluation procedure (best of 5, 6x budget, repair capped at 50 moves),
# 16 chunks each, rollout seeds 0-2; the seed-0 pass saves the selected meshes.
#
#   utilities/paper_procedure_transfer.sh <label> <config> <checkpoint>
#   SEEDS="0" utilities/paper_procedure_transfer.sh ...   runs only the seeds listed
# Output: out/procedure-transfer/<label>/seed<k>.<suite>.json, meshes under seed0-meshes/.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
LABEL=$1; CFG=$2; CK=$3; O=out/procedure-transfer/$LABEL; mkdir -p "$O"
P="-max_steps_factor 6 -repair_rounds 3 -repair_bar 0.3 -repair_budget 50"
for seed in ${SEEDS:-0 1 2}; do
  save=""; [ "$seed" = 0 ] && save="-save_meshes $O/seed0-meshes"
  for s in curved-transfer curved-holes-transfer; do
    venv/bin/python utilities/score_parallel.py -config "$CFG" -checkpoint "$CK" -suite $s -n 48 -densify 45 \
        -chunks 16 -out "$O/seed$seed.$s.json" -- $P -rollout_seed $seed $save >> "$O/log" 2>> "$O/err" &
  done
  wait
done
