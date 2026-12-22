"""Quick checks that the two simulators and the code behave as intended.

Run:  python test_all.py      (about a minute)
"""
import numpy as np
import torch
from scenario import sample_layouts, EP_STEPS, CTRL_HZ
from simple_sim import SimpleSwarm, build_obs
from policy import ActorCritic


def test_obs_shapes_and_mask():
    rng = np.random.default_rng(0)
    s, g = sample_layouts(rng, 3, 2)
    so, nb, m = build_obs(s, np.zeros_like(s), g)
    assert so.shape == (3, 2, 9) and nb.shape == (3, 2, 2, 6) and m.shape == (3, 2, 2)
    assert (m[..., 0] == 1).all() and (m[..., 1] == 0).all(), "2 drones: one neighbour slot filled"
    assert so.dtype == np.float32 and nb.dtype == np.float32


def test_float32_policy():
    net = ActorCritic()
    assert all(p.dtype == torch.float32 for p in net.parameters())


def test_layout_spacing():
    rng = np.random.default_rng(1)
    for n in (2, 4, 6, 8):
        s, g = sample_layouts(rng, 50, n)
        d = np.linalg.norm(s[:, None] - s[:, :, None], axis=-1) + np.eye(n) * 9
        assert d.min() > 0.3, f"starting drones too close at n={n}"


def test_pybullet_hover_8():
    from pyb_backend import PybSwarm
    rng = np.random.default_rng(2)
    s, _ = sample_layouts(rng, 1, 8)
    sim = PybSwarm(8); sim.reset(s[0])
    for _ in range(EP_STEPS):
        sim.step_velocity(np.zeros((8, 3)))
    p, _ = sim.state(); sim.close()
    assert not sim.crashed.any(), "a hovering drone crashed"
    drift = np.linalg.norm(p - s[0], axis=-1).max()
    print(f"  8 drones hovering 8 s in PyBullet: largest drift {drift:.3f} m")
    assert drift < 0.1


def test_lone_drone_match():
    """One drone, same command sequence in both simulators: paths should agree closely."""
    from pyb_backend import PybSwarm
    start = np.array([[0.0, 0.0, 1.0]], np.float32)
    goal = np.array([[1.0, 0.0, 1.0]], np.float32)
    rng = np.random.default_rng(3)
    cmds = np.repeat(rng.uniform(-0.8, 0.8, (8, 3)), CTRL_HZ, axis=0)  # new command each second
    a = SimpleSwarm(1, 1); a.reset(start[None], goal[None])
    b = PybSwarm(1); b.reset(start)
    err = []
    for c in cmds:
        a.step(c[None, None])
        b.step_velocity(c[None])
        err.append(np.linalg.norm(a.p[0, 0] - b.state()[0][0]))
    b.close()
    print(f"  lone drone, 8 s of random commands: mean path difference {np.mean(err):.3f} m, max {np.max(err):.3f} m")
    assert np.max(err) < 0.3


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
