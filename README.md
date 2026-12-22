# Simulator-to-Simulator Gap of Learned Quadrotor Swarms

Code for the paper of the same name by Joyjeet Singh. Drone-swarm policies are trained in a fast
point-mass simulator and flown in gym-pybullet-drones at 2 to 32 drones, to measure whether the loss
on transfer grows with swarm size. Everything runs on an ordinary processor, no GPU needed.

- **Paper:** https://arxiv.org/abs/2612.34739
- **Trained policies, scores and flight recordings:** https://huggingface.co/Joyjeetsingh/droneswarm
  (copy the contents of its `policies/` folder, that is `runs/`, `runs_dw/` and the rest, next to this code
  to rescore or replot without retraining).
- **Paper source:** `paper/` (build with `latexmk -pdf paper.tex`).
- **Licence:** MIT. gym-pybullet-drones, which this code drives, is also MIT.

The notes below are the working record of the study, kept as they were written.

## Working record: swarm gap versus size

Question: when a drone-swarm policy is trained in one simulator and flown in a
different one, does the drop in performance (the "gap") get bigger as the
swarm gets bigger? The second simulator stands in for real flight, so this is a
simulator-to-simulator study, not a real-flight result.

- **Training simulator** (`simple_sim.py`, written for this study): each drone is a
  point that follows its commanded velocity after a short delay. No rotors, no air
  pushed down by other drones (downwash), no physical contact. Its response is fitted to one
  PyBullet drone flying alone (`sysid_pybullet.py` writes `sysid.json`).
- **Test simulator** (`pyb_backend.py`): [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones)
  (MIT licence), Crazyflie 2.x model, full rigid-body physics at 240 Hz with ground effect and drag,
  its PID controller at 48 Hz turning velocity commands into motor speeds. Three versions of downwash:
  `no_downwash`, `capped_downwash` (push limited to one drone body weight) and `library_downwash`
  (the library's formula as written, which has no upper limit; see the write-up).
- **Task** (`scenario.py`): 2, 4, 6 or 8 drones start on a 0.75 m circle at about 1 m height and must
  fly to the opposite side within 8 s, so all paths cross near the centre.
- **Policy** (`policy.py`): one small network shared by all drones (float32). Each drone sees its goal,
  its velocity, its last command and its 2 nearest neighbours.
- **Training** (`train.py`): PPO, 300 updates of about 49,000 steps each (about 14.7 million steps per run).
  Each size is trained plain and with domain randomisation (`--dr`: response speed, damping, strength,
  delay and sensor noise vary per drone and per episode), 3 seeds each: 24 runs.
- **Scoring** (`evaluate.py`): every policy flies the same 20 layouts per test size (2, 4, 6, 8 drones) in the
  simple simulator and in all three PyBullet versions, with no exploration noise.

## Install on a 2017 Intel Mac

Nothing here was run on a Mac. Everything was run on Linux (cloud machine, 4-core Intel Xeon at 2.1 GHz)
with exactly these package versions. Each package below except PyBullet has a ready-made Intel-Mac
(macOS x86_64) download for Python 3.12 on PyPI, checked 17 Dec 2026.

Why these versions: PyTorch 2.2.2 is the last release built for Intel Macs, it needs NumPy below 2, and the
current gym-pybullet-drones asks for PyTorch 2.13 and NumPy 2.5, so it is installed without its own
dependency list (`--no-deps`). Use float32 throughout (the code does); do not switch to bf16, which a 2017
Intel chip only emulates.

```sh
# 1. Compiler tools (PyBullet is compiled on your Mac; there is no ready-made Mac download)
xcode-select --install

# 2. Python 3.12 from python.org (the macOS 64-bit universal2 installer), then a clean environment
python3.12 -m venv ~/venvs/swarm
source ~/venvs/swarm/bin/activate
pip install --upgrade pip

# 3. Pinned packages
pip install -r requirements-mac.txt

# 4. PyBullet, compiled from source (can take a long while on a dual-core; the flag is the
#    gym-pybullet-drones README's fix for a macOS compile error)
CFLAGS="-Dfdopen=fdopen" pip install --no-cache-dir pybullet==3.2.7

# 5. gym-pybullet-drones at the exact commit used here, without its own dependency pins
git clone https://github.com/utiasDSL/gym-pybullet-drones.git
cd gym-pybullet-drones && git checkout a997b0528a04472111db0d777d17086ab12e8630
pip install --no-deps -e . && cd ..

# 6. Check everything (about a minute)
python test_all.py
```

If step 4 fails to compile: conda-forge publishes ready-made Intel-Mac PyBullet builds
(`conda install -c conda-forge pybullet`), listed as version 3.25 for Python 3.12 when checked on
17 Dec 2026. That route was not tested here, and it may pull in NumPy 2, which PyTorch 2.2.2 cannot use;
if it does, pin `numpy=1.26` in the same conda command. Training (`train.py`) needs only PyTorch and
NumPy, so it works even if PyBullet does not install.

## Run it

```sh
source ~/venvs/swarm/bin/activate
cd swarm_gap

# Timing run first: 5 updates of the largest swarm. Multiply the last wall_s by 60 for one full run.
python train.py --n 8 --updates 5 --out runs/timing

# One run by hand
python train.py --n 4 --seed 0 --updates 300 --out runs/n4_plain_s0
python train.py --n 4 --seed 0 --updates 300 --dr --out runs/n4_dr_s0
python evaluate.py --run runs/n4_plain_s0 --sizes 2 4 6 8 --episodes 20

# Everything (24 runs, two at a time on a dual-core), then the tables
JOBS=2 ./run_all.sh
python analyze.py          # writes results/summary.md and results/summary.json
```

`run_all.sh` skips runs that are already finished, so it can be stopped and restarted.

Measured here (Linux, 4-core Intel Xeon at 2.1 GHz, one core per run, 4 runs at once): about 530 s
(9 minutes) to train one run, about 360 s (6 minutes) to score it, and 96 minutes for all 24 runs. On a
2017 dual-core Intel Mac this is an *estimate* of 1.5 to 3 times slower per core, so roughly 13 to 27
minutes of training per run and 4.5 to 9 hours for all 24 runs with `JOBS=2`. The timing run above
replaces this guess with your Mac's real speed.

## Result of the run reported in the write-up

`runs/` holds all 24 trained policies with their logs and scores, and `results/summary.md` the tables.
With the library's downwash, the share of drones lost in PyBullet rose from 0.8% (2 drones) to 34.2%
(8 drones) with plain training and 23.8% with randomised training. With no downwash or capped
downwash it stayed at 1% or less at every size.

## Part 2: bigger swarms, smaller policies and new tasks

Added on 19 Dec 2026, run on the same cloud machine and the same package versions.

- **Bigger swarms** (`run_big.sh`): 12 and 16 drones on the same circle (so the middle gets more
  crowded), plain and randomised, 3 seeds, each scored at its own size. Neighbours start at least about
  0.2 m apart (the angle jitter narrows above 8 drones; layouts for 2 to 8 drones are unchanged).
  `python analyze.py` folds them into the same tables as the first study.
- **Smaller policies** (`policy.py`): only the actor, the part that flies the drone, is shrunk.
  Post-training: every trained actor's weights are rounded to 8-bit (255 levels), 4-bit (15 levels) or
  ternary (3 levels: minus, zero, plus) per output row, then scored again (`evaluate.py --quant`).
  Ternary-aware: `train.py --quant ternary` trains while flying with ternary weights (2, 8 and 16 drones).
  The actor is about 71 KB in float32, 20 KB at 8 bits, 11 KB at 4 bits and 7 KB ternary.
- **New tasks** (`tasks.py`, `task_sim.py`, `evaluate_tasks.py`), trained with `train.py --task ...`:
  - `formation`: drones start on a rough grid, form a flat ring, then hold it while the ring glides
    1.5 m. Success: mean distance to its slot over the last 4 s under 0.15 m, and no crash.
  - `chase`: one learned pursuer must get within 0.3 m of a scripted evader that flees and dodges
    sideways at about 0.65 m/s. Success: a catch with neither drone crashing over the 8 s.
  - `obstacles`: the circle swap with 3 thin pillars (8 cm radius) near the middle. In PyBullet the
    pillars are solid. Success: at the goal, no crash and no pillar touched.
- `JOBS=2 ./run_big.sh` then `JOBS=2 ./run_part2.sh` run all of part 2 (both skip anything already
  finished), then `python analyze.py` and `python analyze_part2.py` write `results/summary.md` and
  `results/part2.md`. Part 2 took 2 hours 36 minutes here on 4 cores.

Result of part 2 (tables in `results/summary.md` and `results/part2.md`): with the library's downwash
the share of drones lost levelled off near 40% at 12 and 16 drones; the capped downwash, harmless up to
8 drones, cost 11% at 16. 8-bit, 4-bit and ternary-aware actors matched full precision; ternary rounding
after training was unsteady at 16 drones. Formation and obstacles kept small gaps; in the chase the
pursuer crashed in about a third of PyBullet flights even without downwash.

## Replay page

`python record_flights.py` records one typical flight per task (seed-0 policies) in the training
simulator and each PyBullet version and writes `replay/flights.json`; `replay/index.html` plays them
back side by side (serve the folder, for example `python -m http.server` inside `replay/`, and open it
in a browser). `python classify_crashes.py runs/n8_plain_s0 8` sorts library-downwash crashes by
whether the strongest push came from a drone above or from one almost level with it.

## Part 3: the paper's runs (20 Dec 2026)

A fourth downwash version, `measured_downwash`, scales the library formula so a drone 30 cm directly
above pushes with 9 g-force, the figure Shi et al. (Neural-Swarm, ICRA 2020) measured between two
Crazyflies, and treats height gaps under 10 cm as 10 cm. The library's own formula is about 9.5 times
stronger at 30 cm.

```bash
python check_downwash_fit.py      # one drone hovering under another: training simulator vs PyBullet
JOBS=2 ./run_paper.sh             # 36 trainings (downwash-trained, fixed spacing, seeds 3 and 4) and their scores,
                                  # then every earlier swap policy re-scored under the measured downwash
JOBS=2 ./run_paper2.sh            # smaller policies and the three tasks under the measured downwash
python analyze_paper.py           # results/paper.md and results/paper.json
python make_figures.py            # paper/figures/*.pdf
python make_tables.py             # paper/numbers.tex and paper/tables/*.tex (every number in the paper)
cd paper && latexmk -pdf paper.tex
```

New training flags: `--dw_train` adds the measured downwash to the training simulator (its strength
there, `DW_RESPONSE = 0.5` in `simple_sim.py`, was fitted so a drone hovering under another sinks as
in PyBullet, within 3 mm); `--spacing fixed` grows the circle with the swarm (radius 0.75 m times n/8)
so neighbours start as far apart as 8 drones do on the standard circle.

## Part 4: the review fixes (20 Dec 2026)

After an outside-style review of the draft, the paper was rebuilt around twelve test conditions and
three new training setups. All of it ran on the same cloud machine and package versions.

New test conditions in `pyb_backend.py` (pass any of them to `evaluate.py --conditions`):

- `fitted_downwash`: the measured version capped at 0.35 drone weights, which agrees with both Shi et al.
  (9 g at 30 cm) and Kiran et al. (35% of hover thrust lost at 13 cm).
- `dw_k020`, `dw_k035`, `dw_k060`, `dw_k100`: the library formula times 0.2, 0.35, 0.6 and 1, with
  height gaps under 10 cm counted as 10 cm. `dw_k100` has the library's strength without its blow-up
  near level flight.
- `lowthrust_no`, `lowthrust_measured`, `lowthrust_library`: the drone's thrust-to-weight cut from the
  model's 2.25 to 1.4, the figure for a stock Crazyflie.

New training options:

- `train.py --layout blocks`: drones fly in blocks of four, each a diagonal swap on a 0.6 m square, with
  blocks 1.2 m apart, so every crossing has four drones however big the swarm (n must be a multiple of 4).
- `train.py --dw_rand`: a random downwash strength per episode, between the measured version and the
  library's (log-uniform).
- `SWARM_VMAX=2 SWARM_EPISODE_S=4 python train.py ...`: the faster swap. `evaluate.py` refuses to score a
  policy if these two settings differ from the ones it was trained with.

New scripts:

- `check_hover_under.py`: one drone told to hover 30 cm and 13 cm under another for 3 s, under every
  condition; writes `results/hover_under.json`.
- `classify_all.py`: sorts every crash by its likely cause over the 2 s before it (contact, a push from
  overhead, a push from a near-level neighbour, or other); writes `crashes_<condition>.json` per run.

```bash
JOBS=4 ./run_review.sh    # 223 jobs: re-scores, 93 trainings (blocks, fast swap, random strength,
                          # extra seeds for every variant) and the crash sorting
JOBS=4 ./run_review2.sh   # the fitted and low-thrust conditions for the remaining policies
python check_hover_under.py
python analyze_paper.py && python make_figures.py && python make_tables.py
cd paper && latexmk -pdf paper.tex
```

Both run scripts skip finished pieces, so they can be stopped and restarted. Together they took about
seven and a half hours on 4 cores.

## Part 5: the second review's fixes (20 Dec 2026)

- **Stricter score:** `evaluate.py` now also writes `success_nc` (reached the goal and never came within
  0.15 m of another drone), `touched` and `near` (close encounters per drone, centres within 0.3 m), in both
  simulators. The training simulator lets drones pass through each other, so `success` alone can hide touches there.
- **Training-simulator fits:** `sysid_pybullet.py` takes `SYSID_COND`, `SYSID_CMD`, `SYSID_Z0`, `SYSID_LIMITS`
  and `SYSID_OUT` (see its docstring); `sysid_low.json` is the fit to the low-thrust drone, with a climb limit.
  `SWARM_SYSID=sysid_low.json` makes `train.py` and `evaluate.py` use it (the choice is saved in meta.json and
  checked). Never overwrite `sysid.json`: a refit in a new process can come out slightly different.
- **New scripts:** `replay_alone.py` replays each crashed drone's commands on a lone drone; `lone_limit.py`
  finds how sharp a command change a lone drone survives; `analyze_review3.py` and `make_review3_tables.py`
  turn the runs into `results/review3.json`, `paper/numbers_r3.tex` and two tables.

```bash
JOBS=4 ./run_review3.sh          # 210 jobs: 30 refitted low-thrust trainings, re-scores, cross-size flights,
                                 # crash sorting with saved features, replays
python lone_limit.py
python analyze_review3.py && python make_review3_tables.py
python analyze_paper.py && python make_figures.py && python make_tables.py
cd paper && latexmk -pdf paper.tex
```

## Part 6: the third review's fixes (20 Dec 2026)

- New test conditions in `pyb_backend.py`: `thrust_17_*`, `thrust_20_*`, `thrust_26_*` (thrust-to-weight 1.7, 2.0
  and 2.6, with `_no` or `_measured` downwash); `*_af`, the attitude-first motor rule (when a motor would exceed its
  maximum, all four are lowered together, as in the Crazyflie firmware since pull request 1147, instead of the
  library's PID clipping each motor alone); `spreading_wake`, a wake that widens with depth, fitted to the two
  published measurements. For changed thrust the controller's own motor limit now follows the environment's.
- `crash_joint.py` sorts each crash by cause and replays it on a lone drone in one pass, and replays every survivor.
- `run_review4.sh` runs all of it (76 jobs); `analyze_paper.py` now also reads `eval_v4.json`.

## Files

| file | what it does |
|---|---|
| `scenario.py` | task layout, episode length, collision distance |
| `simple_sim.py` | training simulator and per-drone observations |
| `sysid_pybullet.py` | fits the training simulator's response to one PyBullet drone, writes `sysid.json` |
| `pyb_backend.py` | PyBullet test simulator, four downwash versions |
| `policy.py` | shared actor-critic network |
| `train.py` | PPO training |
| `evaluate.py` | scores one policy in both simulators |
| `analyze.py` | tables of the gap against swarm size |
| `run_all.sh` | the full 24-run study |
| `test_all.py` | sanity checks |
| `tasks.py`, `task_sim.py` | the three new tasks, shared by both simulators |
| `evaluate_tasks.py` | scores a new-task policy in both simulators |
| `run_big.sh`, `run_part2.sh` | part 2 runs |
| `analyze_part2.py` | tables for smaller policies and new tasks |
| `check_downwash_fit.py` | hover-under test of the training simulator's downwash |
| `run_paper.sh`, `run_paper2.sh` | the paper's runs |
| `analyze_paper.py`, `make_figures.py`, `make_tables.py` | the paper's tables, figures and numbers |
| `run_review.sh`, `run_review2.sh` | the review-fix runs |
| `check_hover_under.py`, `classify_all.py` | hover-under check and crash causes |
| `run_review3.sh`, `replay_alone.py`, `lone_limit.py` | the second review's runs |
| `analyze_review3.py`, `make_review3_tables.py` | their tables and numbers |
| `run_review4.sh`, `crash_joint.py` | the third review's runs |
| `paper/` | the LaTeX paper |
| `results/` | the tables from the run reported in the write-up, and the first failed round |

## Scores

- **success**: share of drones within 0.2 m of their goal at the end and not crashed
- **collisions per drone per minute**: each time a drone comes within 0.15 m (centre to centre) of another counts once
- **crashed**: share of drones that fell below 0.1 m or tipped past about 69 degrees (PyBullet only)
- **gap**: PyBullet score minus simple-simulator score on the same layout
