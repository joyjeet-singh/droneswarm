"""One drone told to hover 30 cm (and 13 cm) under another, 3 s, under every test condition.

Writes results/hover_under.json: the lower drone's height after 3 s, starting at 1.0 m.
Real Crazyflies hover in this arrangement (Shi et al. 2020 at 30 cm; Kiran et al. 2025 stacked at 13 cm),
so a condition that drives the lower drone to the floor here pushes harder than real air.
"""
import json, os
import numpy as np
from pyb_backend import PybSwarm, CONDITIONS

out = {}
for c in CONDITIONS:
    out[c] = {}
    for gap in (0.30, 0.13):
        s = PybSwarm(2, c); s.reset(np.array([[0, 0, 1.0 + gap], [0, 0, 1.0]]))
        for _ in range(72):
            s.step_velocity(np.zeros((2, 3)))
        p, _ = s.state()
        out[c][f"{int(gap*100)}cm"] = dict(lower_z=float(p[1, 2]), crashed=bool(s.crashed[1]))
        s.close()
    print(c, out[c])
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/hover_under.json", "w"), indent=1)
