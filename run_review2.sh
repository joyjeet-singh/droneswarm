#!/usr/bin/env bash
# After run_review.sh: every plain swap policy under the fitted downwash (measured, capped at 0.35 weights),
# crashes sorted by cause under the low-thrust drone, and the blocks and fixed-spacing policies
# under the low-thrust drone (does the low-thrust gap follow crowding or count?).
set -euo pipefail
cd "$(dirname "$0")"
python -c "import torch, pybullet" 2>/dev/null || { echo "Activate the environment first (see README)"; exit 1; }
JOBS=${JOBS:-2}; EPISODES=${EPISODES:-20}
(for n in 16 12 8 6 4 2; do for s in 0 1 2 3 4; do r=runs/n${n}_plain_s$s
  echo "[ -f $r/eval_v2_FIT.json ] || python evaluate.py --run $r --sizes $n --episodes $EPISODES --conditions fitted_downwash --out $r/eval_v2_FIT.json > $r.eval_v2_FIT.txt 2>&1"
done; done
for n in 16 8; do for s in 0 1 2 3 4; do for c in lowthrust_no lowthrust_measured; do r=runs/n${n}_plain_s$s
  echo "[ -f $r/crashes_$c.json ] || python classify_all.py --run $r --n $n --condition $c --episodes $EPISODES > $r.crashes_$c.txt 2>&1"
done; done; done
for g in runs_blocks/n*_blocks_s? runs_fixed/n*_fixed_s?; do n=$(basename "$g" | sed 's/^n\([0-9]*\)_.*/\1/')
  echo "[ -f $g/eval_v2_LOW.json ] || python evaluate.py --run $g --sizes $n --episodes $EPISODES --conditions lowthrust_no lowthrust_measured --out $g/eval_v2_LOW.json > $g.eval_v2_LOW.txt 2>&1"
done) | xargs -P "$JOBS" -I{} bash -c '{}'
