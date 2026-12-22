#!/bin/bash
# Second review's runs (20 Dec 2026). Every job skips itself if its output exists, so the script can be restarted.
#   T  low-thrust policies trained in a training simulator refitted to the low-thrust drone (sysid_low.json)
#   E  eval_v3: re-scores with the contact-free success and close-encounter counts
#   X  16-drone policies flown at every smaller size
#   C  crash sorting with per-crash features (for the cut-off check)
#   R  crashes replayed on a lone drone with the same commands
cd "$(dirname "$0")"; source "${SWARM_VENV:-$HOME/venvs/swarm}/bin/activate" 2>/dev/null || true
JOBS=${JOBS:-4}; EP=${EPISODES:-20}
PLAIN="no_downwash capped_downwash measured_downwash fitted_downwash library_downwash lowthrust_no lowthrust_measured"
LAY="no_downwash measured_downwash library_downwash lowthrust_no"
LOW="lowthrust_no lowthrust_measured lowthrust_library"
{
for s in 0 1 2 3 4; do for n in 16 12 8 6 4 2; do r=runs_lowfit/n${n}_lowfit_s$s
  echo "export SWARM_SYSID=sysid_low.json; [ -f $r/done ] || { python train.py --n $n --seed $s --updates 300 --out $r > $r.train.txt 2>&1 && touch $r/done; }; [ -f $r/eval_v3.json ] || python evaluate.py --run $r --sizes $n --episodes $EP --conditions $LOW --out $r/eval_v3.json > $r.eval_v3.txt 2>&1"
done; done
for s in 0 1 2 3 4; do for n in 16 12 8 6 4 2; do r=runs/n${n}_plain_s$s
  echo "[ -f $r/eval_v3.json ] || python evaluate.py --run $r --sizes $n --episodes $EP --conditions $PLAIN --out $r/eval_v3.json > $r.eval_v3.txt 2>&1"
done; done
for d in runs_blocks/n*_blocks_s? runs_fixed/n*_fixed_s?; do n=$(basename $d | sed 's/^n\([0-9]*\)_.*/\1/')
  echo "[ -f $d/eval_v3.json ] || python evaluate.py --run $d --sizes $n --episodes $EP --conditions $LAY --out $d/eval_v3.json > $d.eval_v3.txt 2>&1"
done
for s in 0 1 2 3 4; do r=runs/n16_plain_s$s
  echo "[ -f $r/eval_x.json ] || python evaluate.py --run $r --sizes 2 4 6 8 12 --episodes $EP --conditions $LAY --out $r/eval_x.json > $r.eval_x.txt 2>&1"
done
for s in 0 1 2 3 4; do for n in 16 8; do r=runs/n${n}_plain_s$s
  for c in no_downwash capped_downwash measured_downwash library_downwash lowthrust_no lowthrust_measured; do
    echo "[ -f $r/crashes2_$c.json ] || python classify_all.py --run $r --n $n --condition $c --out $r/crashes2_$c.json > /dev/null 2>&1"
  done
  for c in no_downwash measured_downwash lowthrust_no lowthrust_measured; do
    echo "[ -f $r/replay_$c.json ] || python replay_alone.py --run $r --n $n --condition $c > /dev/null 2>&1"
  done
done; done
for s in 0 1 2 3 4; do for n in 2 16; do r=runs_fast/n${n}_fast_s$s
  echo "export SWARM_VMAX=2 SWARM_EPISODE_S=4; [ -f $r/replay_no_downwash.json ] || python replay_alone.py --run $r --n $n --condition no_downwash > /dev/null 2>&1"
done; done
} > /tmp/review3_jobs.txt
mkdir -p runs_lowfit
wc -l /tmp/review3_jobs.txt
tr '\n' '\0' < /tmp/review3_jobs.txt | xargs -0 -P $JOBS -I{} bash -c '{}'
echo ALL_DONE
