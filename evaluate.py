"""Score one trained policy in both simulators on the same starting layouts.

Example:  python evaluate.py --run runs/n4_plain_s0 --sizes 4 --episodes 30

For each swarm size it flies the same set of layouts twice: once in the simple
simulator it was trained in (nominal physics, no randomisation) and once in
PyBullet. The policy acts without exploration noise (its mean action).

Scores, per episode:
  success     share of drones within 0.2 m of their goal at the end, and not crashed
  coll        collisions per drone per minute: each time a drone comes within
              0.15 m (centre to centre) of another drone counts once
  final_dist  mean distance to goal at the end, metres
  crashed     share of drones that fell or flipped (PyBullet only; always 0 in the simple simulator)
The gap is PyBullet minus simple, per layout, then averaged.
PyBullet is run in three forms ("conditions"): no downwash, downwash capped at
one body weight, and the library's own uncapped downwash formula.
"""
import argparse, json, os, time
import numpy as np
import torch
from policy import ActorCritic, quantize_actor_
from scenario import sample_layouts, sample_layouts_blocks, spacing_radius, EPISODE_S, EP_STEPS, CTRL_HZ, CONTACT_DIST, VMAX
from simple_sim import SimpleSwarm, build_obs, pair_dists

EVAL_SEED = 12345


class policy_fn:
    """Wraps the network; remembers the previous action, which is part of the observation."""
    def __init__(self, net):
        self.net = net; self.prev = None

    def reset(self):
        self.prev = None

    def __call__(self, p, v, goals):
        prev = np.zeros_like(p) if self.prev is None else self.prev
        s, nb, m = build_obs(p[None], v[None], goals[None], prev[None])
        a = self.net.act_mean(torch.from_numpy(s), torch.from_numpy(nb), torch.from_numpy(m)).numpy()[0]
        self.prev = a
        return VMAX * a


NEAR_DIST = 0.3   # a close encounter: centres within 0.3 m (the training reward's closeness radius)


def score(dist_end, onsets, crashed, n, t_goal=None, touched=None, near=None):
    minutes = EP_STEPS / CTRL_HZ / 60
    ok = (dist_end < 0.2) & ~crashed
    out = dict(success=float(ok.mean()), coll=float(onsets / n / minutes),
               final_dist=float(dist_end.mean()), crashed=float(crashed.mean()))
    if touched is not None:   # stricter score: also never within the collision distance of another drone
        out["success_nc"] = float((ok & ~touched).mean()); out["touched"] = float(touched.mean())
    if near is not None:      # close-encounter onsets per drone over the episode
        out["near"] = float(near / n)
    if t_goal is not None:   # seconds until first within 0.2 m of goal (episode length if never; crashed count as never)
        tg = np.where(crashed, EP_STEPS / CTRL_HZ, t_goal)
        out["t_goal"] = float(tg.mean())
    return out


def run_simple(act, start, goal, downwash=False):
    n = start.shape[0]
    sim = SimpleSwarm(1, n, dr=False, downwash=downwash)
    sim.reset(start[None], goal[None])
    act.reset()
    onsets = 0
    tg = np.full(n, EP_STEPS / CTRL_HZ)
    D0 = pair_dists(start[None])[0]
    touched = np.zeros(n, bool); in_near = D0 < NEAR_DIST; near = 0
    for t in range(EP_STEPS):
        a = act(sim.p[0], sim.v[0], goal) / VMAX
        _, _, info = sim.step(a[None])
        onsets += info["onsets"].sum()
        D = pair_dists(sim.p[:1])[0]
        touched |= (D < CONTACT_DIST).any(1)
        nn = D < NEAR_DIST; near += (nn & ~in_near).sum() / 2; in_near = nn
        tg = np.where((info["dist"][0] < 0.2) & (tg >= EP_STEPS / CTRL_HZ), (t + 1) / CTRL_HZ, tg)
    return score(info["dist"][0], onsets, np.zeros(n, bool), n, tg, touched, near)


def run_pyb(act, start, goal, condition):
    from pyb_backend import PybSwarm
    n = start.shape[0]
    sim = PybSwarm(n, condition)
    sim.reset(start)
    act.reset()
    in_c = pair_dists(start[None])[0] < CONTACT_DIST
    touched = np.zeros(n, bool); in_near = pair_dists(start[None])[0] < NEAR_DIST; near = 0
    onsets = 0
    tg = np.full(n, EP_STEPS / CTRL_HZ)
    for t in range(EP_STEPS):
        p, v = sim.state()
        cmd = act(p, v, goal)
        cmd[sim.crashed] = 0.0
        sim.step_velocity(cmd)
        p, _ = sim.state()
        D = pair_dists(p[None])[0]
        alive = ~sim.crashed
        c = D < CONTACT_DIST
        onsets += (c & ~in_c).sum()
        in_c = c
        touched |= (c & alive[None, :]).any(1) & alive
        nn = D < NEAR_DIST; near += (nn & ~in_near).sum() / 2; in_near = nn
        d_now = np.linalg.norm(goal - p, axis=-1)
        tg = np.where((d_now < 0.2) & (tg >= EP_STEPS / CTRL_HZ), (t + 1) / CTRL_HZ, tg)
    p, _ = sim.state()
    dist = np.linalg.norm(goal - p, axis=-1)
    out = score(dist, onsets, sim.crashed.copy(), n, tg, touched, near)
    sim.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sizes", type=int, nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--out", default=None)
    ap.add_argument("--conditions", nargs="+", default=["no_downwash", "capped_downwash", "library_downwash"])
    ap.add_argument("--quant", default=None, choices=["int8", "int4", "ternary"],
                    help="round the trained actor's weights to this many levels before scoring")
    a = ap.parse_args()
    torch.set_num_threads(1)
    meta = json.load(open(os.path.join(a.run, "meta.json")))
    net = ActorCritic(quant=meta.get("quant")); net.load_state_dict(torch.load(os.path.join(a.run, "policy.pt")))
    if a.quant:
        quantize_actor_(net, a.quant)
    net.eval()
    act = policy_fn(net)
    results = []
    for n in a.sizes:
        rng = np.random.default_rng(EVAL_SEED + n)
        if abs(meta.get("vmax", 1.0) - VMAX) > 1e-9 or abs(meta.get("episode_s", 8.0) - EPISODE_S) > 1e-9:
            raise SystemExit("set SWARM_VMAX and SWARM_EPISODE_S to the values in meta.json before scoring this run")
        if meta.get("sysid", "sysid.json") != os.environ.get("SWARM_SYSID", "sysid.json"):
            raise SystemExit("set SWARM_SYSID to the value in meta.json before scoring this run")
        if meta.get("layout", "circle") == "blocks":
            starts, goals = sample_layouts_blocks(rng, a.episodes, n)
        elif meta.get("spacing", "standard") == "fixed":
            starts, goals = sample_layouts(rng, a.episodes, n, spacing_radius(n))
        else:
            starts, goals = sample_layouts(rng, a.episodes, n)
        t0 = time.time()
        for k in range(a.episodes):
            s = run_simple(act, starts[k], goals[k], downwash=meta.get("dw_train", False))
            b = {c: run_pyb(act, starts[k], goals[k], c) for c in a.conditions}
            results.append(dict(n=n, episode=k, simple=s, pybullet=b))
        print(f"n={n}: {a.episodes} episodes in {time.time()-t0:.0f}s", flush=True)
    out = a.out or os.path.join(a.run, "eval.json")
    json.dump(dict(run=a.run, eval_seed=EVAL_SEED, quant=a.quant or meta.get("quant"),
                   results=results), open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
