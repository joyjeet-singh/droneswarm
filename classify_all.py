"""Sort every crash by its likely cause, under any test-simulator condition.

For each crash, look back over the 2 seconds (48 policy steps) before it:
  contact    another drone's centre came within 0.15 m (the collision distance)
  downwash   no contact, and the push from drones above (the condition's own formula) was at least 0.25 of
             the drone's weight at some step; split into 'overhead' and 'near_level' (strongest pusher under 5 cm higher
             and more than 15 cm away sideways)
  other      neither (for example a hard manoeuvre or a slow drift to the floor)
Writes one JSON per run and condition.

Example:  python classify_all.py --run runs/n8_plain_s0 --n 8 --condition measured_downwash
"""
import argparse, json, os
import numpy as np, torch
import evaluate as EV
from policy import ActorCritic
from scenario import sample_layouts, EP_STEPS, CONTACT_DIST
from pyb_backend import PybSwarm
from simple_sim import pair_dists


def push(env, p, j):
    """Push (N) on drone j from each drone above it, with the condition's own formula; returns (best, dz, dxy, total)."""
    cap = np.inf if env.CAP is None else env.CAP * env.M * env.G
    k = 1.0 if env.SCALE is None else env.SCALE
    if env.CAP == 0:
        return 0.0, 0.0, 0.0, 0.0
    best, bdz, bxy, tot = 0.0, 0.0, 0.0, 0.0
    for i in range(len(p)):
        dz = p[i, 2] - p[j, 2]
        if i == j or dz <= 0:
            continue
        dxy = np.linalg.norm(p[i, :2] - p[j, :2])
        d = max(dz, env.DZ_MIN)
        f = min(cap, k * env.DW_COEFF_1 * (env.PROP_RADIUS / (4 * d)) ** 2
                * np.exp(-.5 * (dxy / (env.DW_COEFF_2 * d + env.DW_COEFF_3)) ** 2))
        tot += f
        if f > best:
            best, bdz, bxy = f, dz, dxy
    return best, bdz, bxy, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--condition", required=True); ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(1)
    net = ActorCritic(); net.load_state_dict(torch.load(f"{a.run}/policy.pt")); net.eval()
    starts, goals = sample_layouts(np.random.default_rng(EV.EVAL_SEED + a.n), a.episodes, a.n)
    counts = {"contact": 0, "overhead": 0, "near_level": 0, "other": 0}
    feats = []   # per crash: closest other drone (m), largest total push (drone weights), strongest pusher dz, dxy (m)
    for k in range(a.episodes):
        act = EV.policy_fn(net); act.reset()
        sim = PybSwarm(a.n, a.condition); sim.reset(starts[k]); env = sim.env
        hist = []
        for t in range(EP_STEPS):
            p, v = sim.state()
            hist = (hist + [(p.copy(), sim.crashed.copy())])[-48:]
            before = sim.crashed.copy()
            cmd = act(p, v, goals[k]); cmd[sim.crashed] = 0.0
            sim.step_velocity(cmd)
            p2, _ = sim.state()
            for j in np.where(sim.crashed & ~before)[0]:
                frames = hist + [(p2, before)]
                close, best, bdz, bxy, tot = False, 0.0, 0.0, 0.0, 0.0
                dmin = np.inf
                for q, cr in frames:
                    alive = ~cr; alive[j] = False
                    d = pair_dists(q[None])[0][j][alive]
                    close |= bool(len(d) and d.min() < CONTACT_DIST)
                    if len(d): dmin = min(dmin, float(d.min()))
                    b_, dz_, dxy_, t_ = push(env, np.where(cr[:, None], -10.0, q), j)
                    if t_ > tot:
                        tot = t_
                    if b_ > best:
                        best, bdz, bxy = b_, dz_, dxy_
                feats.append([float(dmin), float(tot / (env.M * env.G)), float(bdz), float(bxy)])
                if close:
                    counts["contact"] += 1
                elif tot >= 0.25 * env.M * env.G:
                    counts["near_level" if (bdz < 0.05 and bxy > 0.15) else "overhead"] += 1
                else:
                    counts["other"] += 1
        sim.close()
    out = a.out or os.path.join(a.run, f"crashes_{a.condition}.json")
    json.dump(dict(run=a.run, n=a.n, condition=a.condition, episodes=a.episodes, counts=counts, features=feats), open(out, "w"))
    print(a.run, a.n, a.condition, counts)


if __name__ == "__main__":
    main()
