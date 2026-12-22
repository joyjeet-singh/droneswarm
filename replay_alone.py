"""Do the swarm's crashes happen to a drone flying alone with the same commands?

For each layout, the swarm is flown in the test simulator as in evaluate.py and every drone's velocity commands are
recorded. Each drone that crashed is then flown alone from its own start with its own recorded commands (open loop,
no other drones, so no contact and no downwash). If the lone drone also crashes, by the time the swarm drone did plus
0.5 s, the crash came from the manoeuvre the drone was asked to make, not from another drone. As a check of the
replay itself, the same is done for drones that did not crash.

Example:  python replay_alone.py --run runs/n16_plain_s0 --n 16 --condition lowthrust_no
"""
import argparse, json, os
import numpy as np, torch
import evaluate as EV
from policy import ActorCritic
from scenario import sample_layouts, sample_layouts_blocks, EP_STEPS, CTRL_HZ
from pyb_backend import PybSwarm


def lone(start, cmds, condition, until):
    b = PybSwarm(1, condition); b.reset(start[None])
    for t in range(min(until, len(cmds))):
        b.step_velocity(cmds[t][None])
        if b.crashed[0]:
            b.close(); return True
    b.close(); return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--condition", required=True); ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(1)
    meta = json.load(open(os.path.join(a.run, "meta.json")))
    net = ActorCritic(); net.load_state_dict(torch.load(os.path.join(a.run, "policy.pt"))); net.eval()
    rng = np.random.default_rng(EV.EVAL_SEED + a.n)
    starts, goals = (sample_layouts_blocks(rng, a.episodes, a.n) if meta.get("layout") == "blocks"
                     else sample_layouts(rng, a.episodes, a.n))
    act = EV.policy_fn(net)
    out = dict(crashed=0, crashed_alone=0, survived_checked=0, survived_alone_crashed=0)
    for k in range(a.episodes):
        act.reset(); sim = PybSwarm(a.n, a.condition); sim.reset(starts[k])
        cmds = np.zeros((EP_STEPS, a.n, 3)); t_crash = np.full(a.n, -1)
        for t in range(EP_STEPS):
            p, v = sim.state(); c = act(p, v, goals[k]); c[sim.crashed] = 0.0
            cmds[t] = c; before = sim.crashed.copy(); sim.step_velocity(c)
            t_crash[sim.crashed & ~before] = t
        sim.close()
        for j in range(a.n):
            if t_crash[j] >= 0:
                out["crashed"] += 1
                out["crashed_alone"] += lone(starts[k][j], cmds[:, j], a.condition, t_crash[j] + 1 + CTRL_HZ // 2)
            elif out["survived_checked"] < 3 * a.episodes:   # a sample of survivors
                out["survived_checked"] += 1
                out["survived_alone_crashed"] += lone(starts[k][j], cmds[:, j], a.condition, EP_STEPS)
    out.update(run=a.run, n=a.n, condition=a.condition, episodes=a.episodes)
    json.dump(out, open(a.out or os.path.join(a.run, f"replay_{a.condition}.json"), "w"))
    print(out)


if __name__ == "__main__":
    main()
