"""Shared task definition: drones start on a circle and must fly to the opposite point.

Every drone's goal is straight across the circle, so all paths cross near the
centre and the drones have to dodge each other. The same function makes the
starting layouts for training, for scoring in the simple simulator, and for
scoring in PyBullet, so both simulators are scored on identical layouts.
"""
import os
import numpy as np

RADIUS = 0.75        # metres, circle radius (same for every swarm size)
HEIGHT = 1.0         # metres, mean flying height
Z_JITTER = 0.15      # metres, random height offset per drone (start and goal)
CTRL_HZ = 24         # policy decisions per second
EPISODE_S = float(os.environ.get("SWARM_EPISODE_S", 8.0))   # seconds per episode (the fast swap sets 4)
EP_STEPS = int(CTRL_HZ * EPISODE_S)
CONTACT_DIST = 0.15  # metres between centres that counts as a collision
VMAX = float(os.environ.get("SWARM_VMAX", 1.0))   # m/s, largest velocity the policy may command (fast swap: 2)


def sample_layouts(rng, n_envs, n_drones, radius=RADIUS):
    """Return starts and goals, each shaped (n_envs, n_drones, 3), float32.

    radius: circle radius; spacing_radius(n) keeps neighbours as far apart as 8 drones on the 0.75 m circle.
    """
    base = 2 * np.pi * np.arange(n_drones) / n_drones
    rot = rng.uniform(0, 2 * np.pi, size=(n_envs, 1))
    # angle jitter: 0.1 rad for up to 8 drones (as in the first study), narrower for
    # bigger swarms so neighbours on the circle never start closer than about 0.2 m
    jit = min(0.1, 0.15 * 2 * np.pi / n_drones)
    ang = base[None, :] + rot + rng.uniform(-jit, jit, size=(n_envs, n_drones))
    r = radius + rng.uniform(-0.05, 0.05, size=(n_envs, n_drones))
    starts = np.stack([r * np.cos(ang), r * np.sin(ang),
                       HEIGHT + rng.uniform(-Z_JITTER, Z_JITTER, size=(n_envs, n_drones))], -1)
    goals = np.stack([-r * np.cos(ang), -r * np.sin(ang),
                      HEIGHT + rng.uniform(-Z_JITTER, Z_JITTER, size=(n_envs, n_drones))], -1)
    return starts.astype(np.float32), goals.astype(np.float32)


def spacing_radius(n_drones):
    """Fixed-spacing variant: the circle grows with the swarm so neighbours start as far apart as 8 drones do."""
    return RADIUS * n_drones / 8


BLOCK_SIDE = 0.6     # metres, side of one 4-drone block (blocks layout)


def sample_layouts_blocks(rng, n_envs, n_drones):
    """Constant-crowding layout: n_drones/4 blocks of 4 on a grid, each block a diagonal swap.

    Each block's 4 drones sit on the corners of a 0.6 m square and fly to the opposite corner,
    so 4 paths cross at every block's centre. Blocks are 1.2 m apart (centre to centre), so the
    nearest drones of neighbouring blocks start 0.6 m apart. Adding drones adds blocks; the
    crowding at each crossing stays the same.
    """
    assert n_drones % 4 == 0, "blocks layout needs a multiple of 4 drones"
    nb = n_drones // 4
    cols = int(np.ceil(np.sqrt(nb)))
    centres = np.array([[(b % cols), (b // cols)] for b in range(nb)], float) * 2 * BLOCK_SIDE
    centres -= centres.mean(0)
    h = BLOCK_SIDE / 2
    corner = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
    xy = (centres[:, None, :] + corner[None]).reshape(-1, 2)            # (n, 2)
    goal_xy = (centres[:, None, :] - corner[None]).reshape(-1, 2)        # opposite corner
    rot = rng.uniform(0, 2 * np.pi, size=n_envs)
    R = np.stack([np.stack([np.cos(rot), -np.sin(rot)], -1), np.stack([np.sin(rot), np.cos(rot)], -1)], -2)
    jit = lambda: rng.uniform(-0.05, 0.05, size=(n_envs, n_drones, 2))
    s_xy = np.einsum("eij,nj->eni", R, xy) + jit()
    g_xy = np.einsum("eij,nj->eni", R, goal_xy) + jit()
    z = lambda: HEIGHT + rng.uniform(-Z_JITTER, Z_JITTER, size=(n_envs, n_drones, 1))
    starts = np.concatenate([s_xy, z()], -1); goals = np.concatenate([g_xy, z()], -1)
    return starts.astype(np.float32), goals.astype(np.float32)
