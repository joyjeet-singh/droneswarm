"""Record real flights for the replay page (replay/index.html).

For each scenario it takes one trained policy (seed 0), picks the scoring layout
whose result under the library's downwash is closest to that policy's 20-layout
average (a typical flight, not a showcase), and flies it in the training
simulator and in each PyBullet version. Every frame stores, per drone: position,
velocity, the commanded velocity and the downwash push it received (in drone
weights), plus crashes. Writes replay/flights.json.

Example:  python record_flights.py
"""
import json, os
import numpy as np
import torch
import tasks as T
from policy import ActorCritic
from scenario import sample_layouts, EP_STEPS, VMAX, CTRL_HZ
from simple_sim import SimpleSwarm, build_obs
from task_sim import TaskSwarm
from pyb_backend import PybSwarm
import evaluate as EV, evaluate_tasks as ET

SCEN = [
    dict(key="swap8", title="Circle swap, 8 drones", run="runs/n8_plain_s0", task="swap", n=8,
         conds=["no_downwash", "capped_downwash", "library_downwash"]),
    dict(key="swap16", title="Circle swap, 16 drones", run="runs/n16_plain_s0", task="swap", n=16,
         conds=["no_downwash", "capped_downwash", "library_downwash"]),
    dict(key="formation8", title="Formation, 8 drones", run="runs_tasks/formation_n8_s0", task="formation", n=8,
         conds=["no_downwash", "library_downwash"]),
    dict(key="obstacles8", title="Obstacles, 8 drones", run="runs_tasks/obstacles_n8_s0", task="obstacles", n=8,
         conds=["no_downwash", "library_downwash"]),
    dict(key="chase", title="Chase, pursuer and evader", run="runs_tasks/chase_n2_s0", task="chase", n=2,
         conds=["no_downwash", "library_downwash"]),
]
CAPS = {"no_downwash": 0.0, "capped_downwash": 1.0, "library_downwash": None}


def downwash_push(p, consts, cap):
    """Downward push each drone receives from all drones above it, in drone weights (library formula)."""
    if cap == 0.0:
        return np.zeros(len(p))
    c1, c2, c3, r, w = consts
    out = np.zeros(len(p))
    for j in range(len(p)):
        for i in range(len(p)):
            dz = p[i, 2] - p[j, 2]
            dxy = np.linalg.norm(p[i, :2] - p[j, :2])
            if i != j and dz > 0 and dxy < 10:
                f = c1 * (r / (4 * dz)) ** 2 * np.exp(-.5 * (dxy / (c2 * dz + c3)) ** 2)
                out[j] += f if cap is None else min(cap * w, f)
    return out / w


def r3(a):
    return np.round(np.asarray(a, float), 3).tolist()


def load(run, task):
    meta = json.load(open(os.path.join(run, "meta.json")))
    net = ActorCritic(self_dim=T.SELF_DIM[task], quant=meta.get("quant"))
    net.load_state_dict(torch.load(os.path.join(run, "policy.pt"))); net.eval()
    return net


def scores(run, n):
    res = [r for r in json.load(open(os.path.join(run, "eval.json")))["results"] if r["n"] == n]
    summary = {c: float(np.mean([r["pybullet"][c]["success"] for r in res])) for c in res[0]["pybullet"]}
    summary["training"] = float(np.mean([r["simple"]["success"] for r in res]))
    crash = {c: float(np.mean([r["pybullet"][c]["crashed"] for r in res])) for c in res[0]["pybullet"]}
    lib = np.array([r["pybullet"]["library_downwash"]["success"] for r in res])
    order = [int(k) for k in np.argsort(np.abs(lib - lib.mean()), kind="stable")]
    return res, summary, crash, order


def fly_simple(net, task, n, L, start, goal):
    frames = []
    if task == "swap":
        sim = SimpleSwarm(1, n, dr=False); sim.reset(start[None], goal[None])
    else:
        sim = TaskSwarm(1, n, task, dr=False); sim.reset(L)
    prev = np.zeros((n, 3), np.float32)
    for t in range(EP_STEPS + 1):
        g = sim.goals[0] if task != "swap" else goal
        if t == EP_STEPS:
            frames.append(dict(p=r3(sim.p[0]), v=r3(sim.v[0]), c=r3(np.zeros((n, 3))), g=r3(g), dw=[0] * n, x=[0] * n)); break
        if task == "swap":
            s, nb, m = build_obs(sim.p, sim.v, goal[None], prev[None])
            a = net.act_mean(torch.from_numpy(s), torch.from_numpy(nb), torch.from_numpy(m)).numpy()[0]
        else:
            a = ET.policy_cmd(net, L, t, sim.p[0], sim.v[0], sim.goals[0], sim.gv[0], prev)
            if task == "chase":
                a[1] = T.evader_cmd(L, t, sim.p)[0] / VMAX
        a = np.clip(a, -1, 1)
        frames.append(dict(p=r3(sim.p[0]), v=r3(sim.v[0]), c=r3(VMAX * a), g=r3(g), dw=[0] * n, x=[0] * n))
        sim.step(a[None]); prev = sim.prev_a[0]
    return frames


def fly_pyb(net, task, n, L, start, goal, cond):
    sim = PybSwarm(n, cond); sim.reset(start)
    e = sim.env
    consts = (e.DW_COEFF_1, e.DW_COEFF_2, e.DW_COEFF_3, e.PROP_RADIUS, e.M * e.G)
    if task == "obstacles":
        sim.add_pillars(L["pillars"][0], T.P_RADIUS, T.P_HEIGHT)
    prev = np.zeros((n, 3), np.float32); frames = []
    for t in range(EP_STEPS + 1):
        p, v = sim.state()
        if task == "swap":
            g = goal
        else:
            gg, gv = T.goals_at(L, t, p[None], v[None]); g = gg[0]
        dw = downwash_push(p, consts, CAPS[cond])
        if t == EP_STEPS:
            frames.append(dict(p=r3(p), v=r3(v), c=r3(np.zeros((n, 3))), g=r3(g), dw=r3(dw), x=sim.crashed.astype(int).tolist())); break
        if task == "swap":
            s, nb, m = build_obs(p[None], v[None], goal[None], prev[None])
            a = net.act_mean(torch.from_numpy(s), torch.from_numpy(nb), torch.from_numpy(m)).numpy()[0]
        else:
            a = ET.policy_cmd(net, L, t, p, v, g, gv[0], prev)
            if task == "chase":
                a[1] = T.evader_cmd(L, t, p[None])[0] / VMAX
        prev = np.clip(a, -1, 1)
        cmd = VMAX * prev.copy(); cmd[sim.crashed] = 0.0
        frames.append(dict(p=r3(p), v=r3(v), c=r3(cmd), g=r3(g), dw=r3(dw), x=sim.crashed.astype(int).tolist()))
        sim.step_velocity(cmd)
    sim.close()
    return frames


def main():
    torch.set_num_threads(1)
    out = dict(hz=CTRL_HZ, scenarios=[])
    for S in SCEN:
        task, n = S["task"], S["n"]
        net = load(S["run"], task)
        res, summary, crash, order = scores(S["run"], n)
        if task == "swap":
            starts, goals = sample_layouts(np.random.default_rng(EV.EVAL_SEED + n), 20, n)
        else:
            rng = np.random.default_rng(ET.EVAL_SEED + n)
            lays = [T.make_layout(task, rng, 1, n) for _ in range(20)]
        # a typical flight: the replayed crash share under the library's downwash must sit within
        # one drone of this policy's 20-layout average (single flights there are chaotic)
        for k in order[:8]:
            if task == "swap":
                start, goal, L = starts[k], goals[k], None
            else:
                L = lays[k]; start, goal = L["starts"][0], None
            lib = fly_pyb(net, task, n, L, start, goal, "library_downwash")
            if abs(np.mean(lib[-1]["x"]) - crash["library_downwash"]) <= 1.0 / n + 1e-9:
                break
        rec = res[k]
        sims = {"training": fly_simple(net, task, n, L, start, goal)}
        for c in S["conds"]:
            sims[c] = lib if c == "library_downwash" else fly_pyb(net, task, n, L, start, goal, c)
        got = {c: sum(sims[c][-1]["x"]) for c in S["conds"]}
        print(S["key"], "episode", k, "crashed in replay", got, "average crashed share", crash, flush=True)
        extra = {}
        if task == "obstacles":
            extra = dict(pillars=r3(L["pillars"][0]), pillar_r=T.P_RADIUS)
        if task == "chase":
            extra = dict(catch=T.C_CATCH, box=T.C_BOX)
        out["scenarios"].append(dict(key=S["key"], title=S["title"], task=task, n=n, episode=k,
                                     run=S["run"], summary=summary, crashed_avg=crash, sims=sims, **extra))
    os.makedirs("replay", exist_ok=True)
    json.dump(out, open("replay/flights.json", "w"), separators=(",", ":"))
    print("wrote replay/flights.json", os.path.getsize("replay/flights.json") // 1024, "KB")


if __name__ == "__main__":
    main()
