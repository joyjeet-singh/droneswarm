"""Check that the training simulator's downwash matches PyBullet's measured_downwash for one drone
left hovering 20 or 30 cm under another (both told to hold still for 4 s).

Example:  python check_downwash_fit.py
"""
import numpy as np
from pyb_backend import PybSwarm
from simple_sim import SimpleSwarm

for gap in [0.3, 0.2]:
    starts = np.array([[0, 0, 1.0 + gap], [0, 0, 1.0]], np.float32)
    b = PybSwarm(2, "measured_downwash"); b.reset(starts); zb = []
    for t in range(96):
        b.step_velocity(np.zeros((2, 3))); zb.append(b.state()[0][1, 2])
    s = SimpleSwarm(1, 2, downwash=True); s.reset(starts[None], starts[None]); zs = []
    for t in range(96):
        s.step(np.zeros((1, 2, 3))); zs.append(s.p[0, 1, 2])
    zb, zs = np.array(zb), np.array(zs)
    print(f"gap {gap:.1f} m: lower drone ends at {zb[-1]:.3f} m (PyBullet) and {zs[-1]:.3f} m (training sim), "
          f"rms difference {np.sqrt(np.mean((zb - zs) ** 2)) * 1000:.1f} mm")
