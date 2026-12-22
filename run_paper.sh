#!/usr/bin/env bash
# Runs added for the paper (20 Dec 2026). Run after run_all.sh and run_big.sh.
#   - swarms trained WITH the measured downwash in the training simulator: 2, 4, 8, 12, 16 drones
#   - fixed spacing (circle grows with the swarm): 4, 12, 16 drones (8 drones is the standard layout)
#   - seeds 3 and 4 for the plain size study, 2 to 16 drones
#   - every earlier swap policy re-scored under the measured downwash
# Each finished piece is skipped on a rerun.
set -euo pipefail
cd "$(dirname "$0")"
python -c "import torch, pybullet" 2>/dev/null || { echo "Activate the environment first (see README)"; exit 1; }
JOBS=${JOBS:-2}; UPDATES=${UPDATES:-300}; EPISODES=${EPISODES:-20}
COND="no_downwash capped_downwash measured_downwash library_downwash"
mkdir -p runs runs_dw runs_fixed
jobs() {
  for n in 16 12 8 4 2; do for seed in 0 1 2; do
    o=runs_dw/n${n}_dwtrain_s${seed}
    echo "[ -f $o/done ] || { python train.py --n $n --seed $seed --dw_train --updates $UPDATES --out $o > $o.train.txt 2>&1 && touch $o/done; }; [ -f $o/eval.json ] || python evaluate.py --run $o --sizes $n --episodes $EPISODES --conditions $COND > $o.eval.txt 2>&1"
  done; done
  for n in 16 12 4; do for seed in 0 1 2; do
    o=runs_fixed/n${n}_fixed_s${seed}
    echo "[ -f $o/done ] || { python train.py --n $n --seed $seed --spacing fixed --updates $UPDATES --out $o > $o.train.txt 2>&1 && touch $o/done; }; [ -f $o/eval.json ] || python evaluate.py --run $o --sizes $n --episodes $EPISODES --conditions $COND > $o.eval.txt 2>&1"
  done; done
  for n in 16 12 8 6 4 2; do for seed in 3 4; do
    o=runs/n${n}_plain_s${seed}
    echo "[ -f $o/done ] || { python train.py --n $n --seed $seed --updates $UPDATES --out $o > $o.train.txt 2>&1 && touch $o/done; }; [ -f $o/eval.json ] || python evaluate.py --run $o --sizes $n --episodes $EPISODES --conditions $COND > $o.eval.txt 2>&1"
  done; done
  for r in runs/n16_*_s? runs/n12_*_s? runs/n8_*_s? runs/n6_*_s? runs/n4_*_s? runs/n2_*_s?; do
    n=$(basename "$r" | sed 's/^n\([0-9]*\)_.*/\1/')
    echo "[ -f $r/eval_measured.json ] || { [ -f $r/eval.json ] && grep -q measured_downwash $r/eval.json; } || python evaluate.py --run $r --sizes $n --episodes $EPISODES --conditions measured_downwash --out $r/eval_measured.json > $r.eval_measured.txt 2>&1"
  done
}
jobs | xargs -P "$JOBS" -I{} bash -c '{}'
