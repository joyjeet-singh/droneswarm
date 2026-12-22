"""How sharp a command change can a lone drone follow in the test simulator before it crashes?

One drone, alone, no downwash, starts high (3 m for the low-thrust drone, 6 m otherwise, so it cannot reach the
floor) and gets a random velocity command on every axis, changed every 0.5 s, for 20 s; three random sequences per
amplitude. Writes results/lone_limit.json with the share of sequences that ended in a crash.
"""
import json
import numpy as np
from pyb_backend import PybSwarm
from scenario import CTRL_HZ

out = {}
for cond, z0, amps in [("no_downwash", 6.0, [0.7, 0.9, 1.0, 1.2, 1.35, 1.5]),
                       ("lowthrust_no", 3.0, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
                       ("no_downwash_af", 6.0, [0.7, 0.9, 1.0, 1.2, 1.35, 1.5]),
                       ("lowthrust_no_af", 3.0, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])]:
    for amp in amps:
        crashed = 0
        for seed in [7, 8, 9]:
            cmds = np.repeat(np.random.default_rng(seed).uniform(-amp, amp, (40, 3)), CTRL_HZ // 2, axis=0)
            b = PybSwarm(1, cond); b.reset(np.array([[0.0, 0.0, z0]]))
            for c in cmds:
                b.step_velocity(c[None])
                if b.crashed[0]:
                    break
            crashed += int(b.crashed[0]); b.close()
        out[f"{cond}|{amp}"] = crashed / 3
        print(cond, amp, crashed, "of 3", flush=True)
json.dump(out, open("results/lone_limit.json", "w"), indent=1)
