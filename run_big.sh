#!/usr/bin/env bash
# Bigger swarms: 12 and 16 drones x {plain, randomised} x seeds 0,1,2, scored at their own size.
set -euo pipefail
cd "$(dirname "$0")"
JOBS=${JOBS:-2}; UPDATES=${UPDATES:-300}; EPISODES=${EPISODES:-20}
mkdir -p runs
one() {
  n=$1; mode=$2; seed=$3
  out=runs/n${n}_${mode}_s${seed}
  flag=""; [ "$mode" = dr ] && flag="--dr"
  if [ ! -f "$out/done" ]; then
    python train.py --n "$n" --seed "$seed" $flag --updates "$UPDATES" --out "$out" > "$out.train.txt" 2>&1
    touch "$out/done"
  fi
  [ -f "$out/eval.json" ] || python evaluate.py --run "$out" --sizes "$n" --episodes "$EPISODES" > "$out.eval.txt" 2>&1
}
export -f one; export UPDATES EPISODES
for seed in 0 1 2; do for mode in plain dr; do for n in 16 12; do echo "$n $mode $seed"; done; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'one $0 $1 $2'
