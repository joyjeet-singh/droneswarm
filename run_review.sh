#!/usr/bin/env bash
# Runs added after the 20 Dec 2026 review. Run after run_paper.sh and run_paper2.sh.
#   1. every plain swap policy (seeds 0-4, 2 to 16 drones) re-scored under 11 test conditions, with time to goal:
#      the four downwash versions, the downwash strength sweep (dw_k020 to dw_k100) and the low-thrust drone
#   2. new trainings: seeds 3-4 for domain randomisation, downwash training and fixed spacing; the blocks
#      layout (constant crowding, 4 to 32 drones); the fast swap (2 m/s, 4 s); random downwash strength in training
#   3. crashes sorted by cause for the plain policies at 8 and 16 drones, under the four downwash versions
# Each finished piece is skipped on a rerun.
set -euo pipefail
cd "$(dirname "$0")"
python -c "import torch, pybullet" 2>/dev/null || { echo "Activate the environment first (see README)"; exit 1; }
JOBS=${JOBS:-2}; UPDATES=${UPDATES:-300}; EPISODES=${EPISODES:-20}
BASE="no_downwash capped_downwash measured_downwash library_downwash"
SWEEP="dw_k020 dw_k035 dw_k060 dw_k100"
LOW="lowthrust_no lowthrust_measured lowthrust_library"
mkdir -p runs runs_dw runs_fixed runs_blocks runs_fast runs_dwrand
train_eval() {   # $1 out dir, $2 n, $3 extra train flags, $4 env prefix
  echo "[ -f $1/done ] || { $4 python train.py --n $2 --seed $5 $3 --updates $UPDATES --out $1 > $1.train.txt 2>&1 && touch $1/done; }; [ -f $1/eval.json ] || $4 python evaluate.py --run $1 --sizes $2 --episodes $EPISODES --conditions $BASE > $1.eval.txt 2>&1"
}
jobs() {
  for n in 16 12 8 6 4 2; do for s in 0 1 2 3 4; do r=runs/n${n}_plain_s$s
    for g in BASE SWEEP LOW; do
      echo "[ -f $r/eval_v2_$g.json ] || python evaluate.py --run $r --sizes $n --episodes $EPISODES --conditions ${!g} --out $r/eval_v2_$g.json > $r.eval_v2_$g.txt 2>&1"
    done; done; done
  for n in 32 16 8 4; do for s in 0 1 2 3 4; do train_eval runs_blocks/n${n}_blocks_s$s $n "--layout blocks" "" $s; done; done
  for n in 16 12 8 6 4 2; do for s in 3 4; do train_eval runs/n${n}_dr_s$s $n "--dr" "" $s; done; done
  for n in 16 12 8 4 2; do for s in 3 4; do train_eval runs_dw/n${n}_dwtrain_s$s $n "--dw_train" "" $s; done; done
  for n in 16 12 4; do for s in 3 4; do train_eval runs_fixed/n${n}_fixed_s$s $n "--spacing fixed" "" $s; done; done
  for n in 16 12 8 4 2; do for s in 0 1 2 3 4; do train_eval runs_dwrand/n${n}_dwrand_s$s $n "--dw_rand" "" $s; done; done
  for n in 16 8 4 2; do for s in 0 1 2 3 4; do train_eval runs_fast/n${n}_fast_s$s $n "" "SWARM_VMAX=2 SWARM_EPISODE_S=4" $s; done; done
  for n in 16 8; do for s in 0 1 2 3 4; do for c in $BASE; do r=runs/n${n}_plain_s$s
    echo "[ -f $r/crashes_$c.json ] || python classify_all.py --run $r --n $n --condition $c --episodes $EPISODES > $r.crashes_$c.txt 2>&1"
  done; done; done
}
jobs | xargs -P "$JOBS" -I{} bash -c '{}'
