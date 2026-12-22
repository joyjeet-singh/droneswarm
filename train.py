"""Train one shared swarm policy with PPO in the simple simulator (float32, CPU).

Example:  python train.py --n 4 --seed 0 --updates 300 --out runs/n4_plain_s0
          python train.py --n 4 --seed 0 --updates 300 --dr --out runs/n4_dr_s0
"""
import argparse, json, os, time
import numpy as np
import torch
from simple_sim import SimpleSwarm
from task_sim import TaskSwarm
from policy import ActorCritic
import tasks as TK
from scenario import EP_STEPS, CTRL_HZ

AGENTS_PER_UPDATE = 256   # parallel drones per update; envs = 256 // n


def to_t(*xs):
    return [torch.from_numpy(np.ascontiguousarray(x)) for x in xs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dr", action="store_true")
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="swap", choices=list(TK.SELF_DIM))
    ap.add_argument("--dw_train", action="store_true", help="add the measured downwash to the training simulator")
    ap.add_argument("--spacing", default="standard", choices=["standard", "fixed"],
                    help="fixed: the circle grows with the swarm so neighbours start 0.59 m apart")
    ap.add_argument("--layout", default="circle", choices=["circle", "blocks"],
                    help="blocks: 4-drone blocks on a grid, so crowding stays the same as the swarm grows")
    ap.add_argument("--dw_rand", action="store_true",
                    help="random downwash strength per episode, from the measured version up to the library's")
    ap.add_argument("--quant", default=None, choices=[None, "ternary"],
                    help="ternary: fly with ternary actor weights during training")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    E = max(1, AGENTS_PER_UPDATE // len(TK.learners(a.task, a.n)))
    from scenario import spacing_radius
    rad = spacing_radius(a.n) if a.spacing == "fixed" else None
    env = (SimpleSwarm(E, a.n, seed=a.seed, dr=a.dr, downwash=a.dw_train, radius=rad,
                       layout=a.layout, dw_rand=a.dw_rand) if a.task == "swap"
           else TaskSwarm(E, a.n, a.task, seed=a.seed, dr=a.dr))
    Lr = torch.from_numpy(TK.learners(a.task, a.n))     # drones whose experience trains the policy
    nl = len(Lr)
    net = ActorCritic(self_dim=TK.SELF_DIM[a.task], quant=a.quant)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)
    gamma, lam, clip, epochs, mb = 0.99, 0.95, 0.2, 4, 4096
    T = EP_STEPS
    log = open(os.path.join(a.out, "log.jsonl"), "w")
    from scenario import VMAX, EPISODE_S
    meta = dict(vars(a), vmax=VMAX, episode_s=EPISODE_S, sysid=os.environ.get("SWARM_SYSID", "sysid.json"), envs=E, steps_per_update=E * nl * T, dtype="float32",
                torch=torch.__version__, numpy=np.__version__)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    t0 = time.time()
    for u in range(a.updates):
        s, nb, m = env.reset()
        S, NB, M, A, LP, R, V = [], [], [], [], [], [], []
        onsets = 0
        with torch.no_grad():
            for t in range(T):
                ts, tnb, tm = to_t(s, nb, m)
                d = net.dist(ts, tnb, tm)
                act = d.sample()
                lp = d.log_prob(act).sum(-1)
                val = net.value(ts, tnb, tm)
                s2, nb2, m2 = s, nb, m
                (s, nb, m), r, info = env.step(act.numpy())
                S.append(ts[:, Lr]); NB.append(tnb[:, Lr]); M.append(tm[:, Lr]); A.append(act[:, Lr])
                LP.append(lp[:, Lr]); V.append(val[:, Lr]); R.append(torch.from_numpy(r)[:, Lr])
                onsets += info["onsets"].sum()
            ts, tnb, tm = to_t(s, nb, m)
            last_v = net.value(ts, tnb, tm)[:, Lr]     # bootstrap: episode is cut by time
        R = torch.stack(R); V = torch.stack(V)
        adv = torch.zeros_like(R); g = torch.zeros_like(last_v)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else V[t + 1]
            delta = R[t] + gamma * nv - V[t]
            g = delta + gamma * lam * g
            adv[t] = g
        ret = adv + V
        flat = lambda xs: torch.stack(xs).reshape(T * E * nl, *xs[0].shape[2:])
        S, NB, M, A, LP = flat(S), flat(NB), flat(M), flat(A), flat(LP)
        adv, ret = adv.reshape(-1), ret.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = S.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, mb):
                j = perm[i:i + mb]
                d = net.dist(S[j], NB[j], M[j])
                lp = d.log_prob(A[j]).sum(-1)
                ratio = (lp - LP[j]).exp()
                pl = -torch.min(ratio * adv[j], ratio.clamp(1 - clip, 1 + clip) * adv[j]).mean()
                vl = ((net.value(S[j], NB[j], M[j]) - ret[j]) ** 2).mean()
                loss = pl + 0.5 * vl
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        minutes = T / CTRL_HZ / 60
        rec = dict(update=u, steps=(u + 1) * E * nl * T, wall_s=round(time.time() - t0, 1),
                   ep_return=float(R.sum(0).mean()),
                   coll_per_drone_min=float(onsets / (E * a.n) / minutes),
                   final_dist=float(info["dist"][:, Lr].mean()),
                   reached=float((info["dist"][:, Lr] < 0.2).mean()),
                   std=float(net.log_std.exp().mean()))
        log.write(json.dumps(rec) + "\n"); log.flush()
        if u % 20 == 0 or u == a.updates - 1:
            print(rec, flush=True)
            torch.save(net.state_dict(), os.path.join(a.out, "policy.pt"))
    torch.save(net.state_dict(), os.path.join(a.out, "policy.pt"))


if __name__ == "__main__":
    main()
