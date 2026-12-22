#!/bin/bash
# Third review's runs (20 Dec 2026). Every job skips itself if its output exists.
#   E  eval_v4: thrust-to-weight 1.7, 2.0, 2.6; the attitude-first motor rule; the spreading wake
#   J  crash causes and lone-drone replays for the same crashes, all survivors replayed
cd "$(dirname "$0")"; source "${SWARM_VENV:-$HOME/venvs/swarm}/bin/activate" 2>/dev/null || true
JOBS=${JOBS:-4}; EP=${EPISODES:-20}
V4="thrust_17_no thrust_20_no thrust_26_no thrust_17_measured thrust_20_measured thrust_26_measured no_downwash_af lowthrust_no_af lowthrust_measured_af spreading_wake"
{
echo "[ -f results/lone_limit.json.v4 ] || { python lone_limit.py > results/lone_limit.txt 2>&1 && touch results/lone_limit.json.v4; }"
for s in 0 1 2 3 4; do for n in 16 12 8 6 4 2; do r=runs/n${n}_plain_s$s
  echo "[ -f $r/eval_v4.json ] || python evaluate.py --run $r --sizes $n --episodes $EP --conditions $V4 --out $r/eval_v4.json > $r.eval_v4.txt 2>&1"
done; done
for s in 0 1 2 3 4; do for n in 16 8; do r=runs/n${n}_plain_s$s
  for c in lowthrust_no lowthrust_measured no_downwash measured_downwash; do
    echo "[ -f $r/joint_$c.json ] || python crash_joint.py --run $r --n $n --condition $c > /dev/null 2>&1"
  done
done; done
for s in 0 1 2 3 4; do r=runs/n16_plain_s$s
  echo "[ -f $r/joint_library_downwash.json ] || python crash_joint.py --run $r --n 16 --condition library_downwash > /dev/null 2>&1"
done
} > /tmp/review4_jobs.txt
wc -l /tmp/review4_jobs.txt
tr '\n' '\0' < /tmp/review4_jobs.txt | xargs -0 -P $JOBS -I{} bash -c '{}'
echo ALL_DONE
