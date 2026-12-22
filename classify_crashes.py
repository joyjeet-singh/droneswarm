"""Under the library downwash, sort each crash by its strongest pusher: a drone above, or one almost level (under 5 cm higher, over 15 cm away).

Example:  python classify_crashes.py runs/n8_plain_s0 8
"""
import sys, numpy as np, torch, json
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import evaluate as EV
from policy import ActorCritic
from scenario import sample_layouts, EP_STEPS
from pyb_backend import PybSwarm
torch.set_num_threads(1)
run, n = sys.argv[1], int(sys.argv[2])
net = ActorCritic(); net.load_state_dict(torch.load(f'{run}/policy.pt')); net.eval()
starts, goals = sample_layouts(np.random.default_rng(EV.EVAL_SEED + n), 20, n)
kinds = {"above": 0, "level": 0}; first_sec = 0; total = 0
for k in range(20):
    act = EV.policy_fn(net); act.reset()
    sim = PybSwarm(n, 'library_downwash'); sim.reset(starts[k]); e = sim.env
    c1, c2, c3, r = e.DW_COEFF_1, e.DW_COEFF_2, e.DW_COEFF_3, e.PROP_RADIUS
    for t in range(EP_STEPS):
        p, v = sim.state()
        before = sim.crashed.copy()
        cmd = act(p, v, goals[k]); cmd[sim.crashed] = 0.0
        sim.step_velocity(cmd)
        new = np.where(sim.crashed & ~before)[0]
        for j in new:
            # strongest pusher in the frame before the crash
            best, bdz, bxy = 0, 0, 0
            for i in range(n):
                dz = p[i, 2] - p[j, 2]; dxy = np.linalg.norm(p[i, :2] - p[j, :2])
                if i != j and dz > 0:
                    f = c1 * (r / (4 * dz)) ** 2 * np.exp(-.5 * (dxy / (c2 * dz + c3)) ** 2)
                    if f > best: best, bdz, bxy = f, dz, dxy
            total += 1
            kinds["level" if (bdz < 0.05 and bxy > 0.15) else "above"] += 1
            first_sec += t < 24
    sim.close()
print(run, n, 'crashes', total, kinds, 'in first second', first_sec)
