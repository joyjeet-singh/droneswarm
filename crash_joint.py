"""Crash causes and lone-drone replays for the same crashes, so the two checks can be compared crash by crash.

For each layout the swarm is flown once in the test simulator (as in evaluate.py). For every crash we record
the closest other drone and the strongest push from above over the 2 s before it (as classify_all.py does),
and we replay that drone's own commands on a lone drone from its own start (as replay_alone.py does). Every
drone that did not crash is replayed too, as a check that a replay alone does not crash drones by itself.
Writes <run>/joint_<condition>.json with one record per crash and the survivor counts.

Example:  python crash_joint.py --run runs/n16_plain_s0 --n 16 --condition lowthrust_no
"""
import argparse, json, os
import numpy as np, torch
import evaluate as EV
from classify_all import push
from policy import ActorCritic
from scenario import sample_layouts, EP_STEPS, CTRL_HZ
from pyb_backend import PybSwarm
from replay_alone import lone
from simple_sim import pair_dists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--condition", required=True); ap.add_argument("--episodes", type=int, default=20)
    a = ap.parse_args()
    torch.set_num_threads(1)
    net = ActorCritic(); net.load_state_dict(torch.load(os.path.join(a.run, "policy.pt"))); net.eval()
    starts, goals = sample_layouts(np.random.default_rng(EV.EVAL_SEED + a.n), a.episodes, a.n)
    act = EV.policy_fn(net)
    crashes, surv, surv_crashed = [], 0, 0
    for k in range(a.episodes):
        act.reset(); sim = PybSwarm(a.n, a.condition); sim.reset(starts[k]); env = sim.env
        cmds = np.zeros((EP_STEPS, a.n, 3)); hist = []; recs = {}
        for t in range(EP_STEPS):
            p, v = sim.state()
            hist = (hist + [(p.copy(), sim.crashed.copy())])[-48:]
            c = act(p, v, goals[k]); c[sim.crashed] = 0.0; cmds[t] = c
            before = sim.crashed.copy(); sim.step_velocity(c); p2, _ = sim.state()
            for j in np.where(sim.crashed & ~before)[0]:
                dmin, tot, bdz, bxy, best = np.inf, 0.0, 0.0, 0.0, 0.0
                for q, cr in hist + [(p2, before)]:
                    alive = ~cr; alive[j] = False
                    d = pair_dists(q[None])[0][j][alive]
                    if len(d):
                        dmin = min(dmin, float(d.min()))
                    b_, dz_, dxy_, t_ = push(env, np.where(cr[:, None], -10.0, q), j)
                    tot = max(tot, t_)
                    if b_ > best:
                        best, bdz, bxy = b_, dz_, dxy_
                recs[int(j)] = dict(episode=k, drone=int(j), t=int(t), min_dist=float(dmin),
                                    push_weights=float(tot / (env.M * env.G)), pusher_dz=float(bdz), pusher_dxy=float(bxy))
        sim.close()
        for j in range(a.n):
            if j in recs:
                recs[j]["alone"] = bool(lone(starts[k][j], cmds[:, j], a.condition, recs[j]["t"] + 1 + CTRL_HZ // 2))
                crashes.append(recs[j])
            else:
                surv += 1; surv_crashed += int(lone(starts[k][j], cmds[:, j], a.condition, EP_STEPS))
    out = dict(run=a.run, n=a.n, condition=a.condition, episodes=a.episodes, crashes=crashes,
               survivors=surv, survivors_crashed_alone=surv_crashed)
    json.dump(out, open(os.path.join(a.run, f"joint_{a.condition}.json"), "w"))
    print(a.run, a.condition, len(crashes), "crashes,", sum(c["alone"] for c in crashes), "alone;",
          surv_crashed, "of", surv, "survivors crashed alone")


if __name__ == "__main__":
    main()
