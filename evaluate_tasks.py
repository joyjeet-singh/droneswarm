"""Score one policy trained on a new task (tasks.py) in both simulators, on identical layouts.

Example:  python evaluate_tasks.py --run runs/formation_n8_s0 --episodes 20

The policy acts without exploration noise. In PyBullet the evader (chase) is a
real simulated drone flown by the same scripted commands, and the pillars
(obstacles) are solid cylinders. Scores are defined in tasks.Scorer.
"""
import argparse, json, os, time
import numpy as np
import torch
import tasks as T
from task_sim import TaskSwarm
from simple_sim import build_obs
from policy import ActorCritic, quantize_actor_
from scenario import EP_STEPS, VMAX

EVAL_SEED = 54321


def policy_cmd(net, L, t, p, v, goals, gv, prev):
    s, nb, m = build_obs(p[None], v[None], goals[None], prev[None])
    x = T.extra_obs({**L}, p[None], gv[None])
    s = np.concatenate([s, x], -1)
    return net.act_mean(torch.from_numpy(s), torch.from_numpy(nb), torch.from_numpy(m)).numpy()[0]


def run_simple(net, L, n):
    sim = TaskSwarm(1, n, L["task"], dr=False)
    sim.reset(L)
    sc = T.Scorer(L, n)
    prev = np.zeros((n, 3), np.float32)
    for t in range(EP_STEPS):
        a = policy_cmd(net, L, t, sim.p[0], sim.v[0], sim.goals[0], sim.gv[0], prev)
        sim.step(a[None]); prev = sim.prev_a[0]
        sc.step(t + 1, sim.p[0], sim.goals[0])
    return sc.result(sim.p[0], sim.goals[0], np.zeros(n, bool))


def run_pyb(net, L, n, condition):
    from pyb_backend import PybSwarm
    sim = PybSwarm(n, condition)
    sim.reset(L["starts"][0])
    if L["task"] == "obstacles":
        sim.add_pillars(L["pillars"][0], T.P_RADIUS, T.P_HEIGHT)
    sc = T.Scorer(L, n)
    prev = np.zeros((n, 3), np.float32)
    for t in range(EP_STEPS):
        p, v = sim.state()
        goals, gv = T.goals_at(L, t, p[None], v[None])
        a = policy_cmd(net, L, t, p, v, goals[0], gv[0], prev)
        if L["task"] == "chase":
            a[1] = T.evader_cmd(L, t, p[None])[0] / VMAX
        prev = np.clip(a, -1, 1)
        cmd = VMAX * prev.copy(); cmd[sim.crashed] = 0.0
        sim.step_velocity(cmd)
        p, v = sim.state()
        goals, _ = T.goals_at(L, t + 1, p[None], v[None])
        sc.step(t + 1, p, goals[0])
    p, v = sim.state()
    goals, _ = T.goals_at(L, EP_STEPS, p[None], v[None])
    out = sc.result(p, goals[0], sim.crashed.copy())
    sim.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", default=None)
    ap.add_argument("--conditions", nargs="+", default=["no_downwash", "capped_downwash", "library_downwash"])
    ap.add_argument("--quant", default=None, choices=["int8", "int4", "ternary"])
    a = ap.parse_args()
    torch.set_num_threads(1)
    meta = json.load(open(os.path.join(a.run, "meta.json")))
    task, n = meta["task"], meta["n"]
    net = ActorCritic(self_dim=T.SELF_DIM[task], quant=meta.get("quant"))
    net.load_state_dict(torch.load(os.path.join(a.run, "policy.pt"))); net.eval()
    if a.quant:
        quantize_actor_(net, a.quant)
    rng = np.random.default_rng(EVAL_SEED + n)
    results = []; t0 = time.time()
    for k in range(a.episodes):
        L = T.make_layout(task, rng, 1, n)
        s = run_simple(net, L, n)
        b = {c: run_pyb(net, L, n, c) for c in a.conditions}
        results.append(dict(task=task, n=n, episode=k, simple=s, pybullet=b))
    print(f"{task} n={n}: {a.episodes} episodes in {time.time()-t0:.0f}s", flush=True)
    out = a.out or os.path.join(a.run, "eval.json")
    json.dump(dict(run=a.run, task=task, n=n, eval_seed=EVAL_SEED, quant=a.quant or meta.get("quant"),
                   results=results), open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
