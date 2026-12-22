#!/usr/bin/env bash
# Second batch for the paper (20 Dec 2026): score the smaller policies and the new tasks
# under the measured downwash too. Run after run_paper.sh. Each finished piece is skipped on a rerun.
set -euo pipefail
cd "$(dirname "$0")"
python -c "import torch, pybullet" 2>/dev/null || { echo "Activate the environment first (see README)"; exit 1; }
JOBS=${JOBS:-2}; EPISODES=${EPISODES:-20}
jobs() {
  for r in runs_tasks/*_s?; do
    echo "[ -f $r/eval_measured.json ] || python evaluate_tasks.py --run $r --episodes $EPISODES --conditions measured_downwash --out $r/eval_measured.json > $r.eval_measured.txt 2>&1"
  done
  for r in runs_q/n*_ternary_s?; do
    n=$(basename "$r" | sed 's/^n\([0-9]*\)_.*/\1/')
    echo "[ -f $r/eval_measured.json ] || python evaluate.py --run $r --sizes $n --episodes $EPISODES --conditions measured_downwash --out $r/eval_measured.json > $r.eval_measured.txt 2>&1"
  done
  for q in int8 int4 ternary; do for r in runs/n16_plain_s[012] runs/n12_plain_s[012] runs/n8_plain_s[012] runs/n6_plain_s[012] runs/n4_plain_s[012] runs/n2_plain_s[012]; do
    n=$(basename "$r" | sed 's/^n\([0-9]*\)_.*/\1/')
    echo "[ -f $r/eval_${q}_measured.json ] || python evaluate.py --run $r --sizes $n --episodes $EPISODES --quant $q --conditions measured_downwash --out $r/eval_${q}_measured.json > $r.eval_${q}_measured.txt 2>&1"
  done; done
}
jobs | xargs -P "$JOBS" -I{} bash -c '{}'
