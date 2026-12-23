#!/bin/bash
# Table 1 and the larger straight-sided set (Section 6.3) for one checkpoint, under the paper's
# evaluation procedure: best of 5 attempts, 6x move budget, split-and-continue repair (3 rounds
# below quality 0.3, each continuation capped at 50 moves).
#   96 in-distribution = straight, polycube, straight-holes, polycube-holes x 24 (8-24 corners)
#   64 larger          = the four *-transfer suites x 16 (25-50 corners)
# Rollout seeds 0-5 on the 96 and 0-3 on the 64, plus one greedy pass (no sampling) per suite.
# One unchunked scorer process per suite and seed, as the paper's runs were scored.
#
#   utilities/paper_score_queue.sh <tag> <config> <checkpoint> [parallel jobs, default 8]
#   EXTRA="..." appends scorer flags; the last copy of a flag wins, so EXTRA="-n_samples 16"
#   scores best of 17.
# Output: out/paper/<tag>/<suite>.<rollout_seed|greedy>.json, read by paper_tables.py and
# head_to_head.py. Finished files are skipped, so an interrupted queue resumes.
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=$1; CFG=$2; CK=$3; P=${4:-8}; OUT=out/paper/$TAG; mkdir -p "$OUT"
PROC="-max_steps_factor 6.0 -repair_rounds 3 -repair_bar 0.3 -repair_budget 50"
EXTRA=${EXTRA:-}
jobs=()
for suite in straight polycube straight-holes polycube-holes; do
  for rs in 0 1 2 3 4 5; do jobs+=("$suite 24 4 $rs"); done
  jobs+=("$suite 24 0 greedy")
done
for suite in straight-transfer polycube-transfer straight-holes-transfer polycube-holes-transfer; do
  for rs in 0 1 2 3; do jobs+=("$suite 16 4 $rs"); done
  jobs+=("$suite 16 0 greedy")
done
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c '
  suite=$0; n=$1; ns=$2; rs=$3; out='"$OUT"'/$suite.$rs.json
  [ -f "$out" ] && exit 0
  seed=0; [ "$rs" != greedy ] && seed=$rs
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 venv/bin/python utilities/score_quality_objective.py \
     -config '"$CFG"' -checkpoint '"$CK"' -n $n -n_samples $ns -rollout_seed $seed -steps 0 \
     -suites $suite '"$PROC $EXTRA"' -out "$out" > '"$OUT"'/$suite.$rs.log 2>&1
  echo "done $suite $rs $(date -u +%T)" >> '"$OUT"'/queue.log'
echo "queue finished $(date -u +%T)" >> "$OUT/queue.log"
