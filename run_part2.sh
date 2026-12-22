#!/usr/bin/env bash
# Part 2: smaller policies and the three new tasks. Run after run_all.sh and run_big.sh.
#   - post-training 8-bit, 4-bit and ternary versions of the 18 plain-trained swarm policies (sizes 2-16)
#   - ternary-aware training at 2, 8 and 16 drones, 3 seeds
#   - formation (4, 8, 16 drones), obstacles (4, 8) and chase (1 pursuer), 3 seeds each
# Every finished piece is skipped on a rerun, so it can be stopped and restarted.
set -euo pipefail
cd "$(dirname "$0")"
python -c "import torch, pybullet" 2>/dev/null || { echo "Activate the environment first (see README)"; exit 1; }
JOBS=${JOBS:-2}; UPDATES=${UPDATES:-300}; EPISODES=${EPISODES:-20}
COND="no_downwash capped_downwash library_downwash"
mkdir -p runs_q runs_tasks
jobs() {
  for seed in 0 1 2; do
    for t in "formation 16" "formation 8" "obstacles 8" "formation 4" "obstacles 4" "chase 2"; do
      set -- $t; o=runs_tasks/${1}_n${2}_s${seed}
      echo "[ -f $o/done ] || { python train.py --task $1 --n $2 --seed $seed --updates $UPDATES --out $o > $o.train.txt 2>&1 && touch $o/done; }; [ -f $o/eval.json ] || python evaluate_tasks.py --run $o --episodes $EPISODES > $o.eval.txt 2>&1"
    done
    for n in 16 8 2; do
      o=runs_q/n${n}_ternary_s${seed}
      echo "[ -f $o/done ] || { python train.py --n $n --seed $seed --quant ternary --updates $UPDATES --out $o > $o.train.txt 2>&1 && touch $o/done; }; [ -f $o/eval.json ] || python evaluate.py --run $o --sizes $n --episodes $EPISODES --conditions $COND > $o.eval.txt 2>&1"
    done
  done
  for q in ternary int4 int8; do
    for r in runs/n16_plain_s? runs/n12_plain_s? runs/n8_plain_s? runs/n6_plain_s? runs/n4_plain_s? runs/n2_plain_s?; do
      [ -d "$r" ] || continue
      n=$(basename "$r" | sed 's/^n\([0-9]*\)_.*/\1/')
      echo "[ -f $r/eval_$q.json ] || python evaluate.py --run $r --sizes $n --episodes $EPISODES --quant $q --out $r/eval_$q.json --conditions $COND > $r.eval_$q.txt 2>&1"
    done
  done
}
jobs | xargs -P "$JOBS" -I{} bash -c '{}'
