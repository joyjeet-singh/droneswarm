"""The simple training simulator: many swarms stepped at once with NumPy.

Each drone is a point that follows its commanded velocity after a short delay:
sideways with a springy (second-order) response that can overshoot, upwards
with a simple lag. There is no air pushed down by other drones, no rotors, no
tilting and no physical contact: drones pass through each other and are only
penalised for getting too close. The response constants are fitted to one
drone flying alone in PyBullet (sysid.json), so a lone drone behaves alike in
both simulators.

With domain randomisation ("dr"), every episode draws a different response
time, motor strength, command delay and sensor noise, so the policy cannot
rely on one exact set of physics.
"""
import json, os
import numpy as np
from scenario import sample_layouts, sample_layouts_blocks, EP_STEPS, CTRL_HZ, CONTACT_DIST, VMAX

SMOOTH = 0.2  # penalty on changing the command from one step to the next (see README)
K_NEIGH = 2   # each drone sees its 2 nearest neighbours (as in Huang et al. 2023)
HERE = os.path.dirname(os.path.abspath(__file__))


def nominal_params():
    """Response constants fitted to one PyBullet drone by sysid_pybullet.py."""
    return json.load(open(os.path.join(HERE, os.environ.get("SWARM_SYSID", "sysid.json"))))


def build_obs(p, v, goals, prev_a=None, rng=None, noise=0.0):
    """Per-drone observation. p, v, goals: (E, N, 3).

    Returns self_obs (E,N,9) = [goal - position, velocity, previous action],
    neigh_obs (E,N,K,6) = [neighbour position - mine, neighbour velocity - mine],
    mask (E,N,K) = 1 where a neighbour slot is filled.
    """
    E, N, _ = p.shape
    if noise > 0 and rng is not None:
        p = p + rng.normal(0, noise, p.shape).astype(np.float32)
        v = v + rng.normal(0, noise, v.shape).astype(np.float32)
    g = goals - p
    gn = np.linalg.norm(g, axis=-1, keepdims=True)
    g = g * np.minimum(1.0, 2.0 / np.maximum(gn, 1e-6))   # cap at 2 m
    if prev_a is None:
        prev_a = np.zeros_like(p)
    self_obs = np.concatenate([g, v, prev_a], -1)
    K = min(K_NEIGH, N - 1)
    rel_p = p[:, None, :, :] - p[:, :, None, :]           # (E,N,N,3): j relative to i
    rel_v = v[:, None, :, :] - v[:, :, None, :]
    d = np.linalg.norm(rel_p, axis=-1)
    d[:, np.arange(N), np.arange(N)] = np.inf
    idx = np.argsort(d, axis=-1)[:, :, :K]                  # (E,N,K)
    ei = np.arange(E)[:, None, None]; ni = np.arange(N)[None, :, None]
    nb = np.concatenate([rel_p[ei, ni, idx], rel_v[ei, ni, idx]], -1)
    neigh = np.zeros((E, N, K_NEIGH, 6), np.float32)
    mask = np.zeros((E, N, K_NEIGH), np.float32)
    neigh[:, :, :K] = nb; mask[:, :, :K] = 1.0
    return self_obs.astype(np.float32), neigh, mask


# Downwash for the training simulator (optional): the same "measured" formula as the test
# simulator's measured_downwash version (pyb_backend.MeasuredDownwash), applied as a downward
# acceleration. Crazyflie constants from gym-pybullet-drones' cf2x.urdf.
DW_C1, DW_C2, DW_C3, PROP_R, MASS = 2267.18, 0.16, -0.11, 2.31348e-2, 0.027
DW_SCALE = 0.009 * 9.81 / (DW_C1 * (PROP_R / (4 * 0.30)) ** 2)
DW_DZ_MIN = 0.10
DW_SCALE_REL = DW_SCALE   # the measured version relative to the library's formula (about 0.105)
# The point drone's vertical lag stands for the closed-loop controller, which in PyBullet partly
# fights the push. Halving the push fits PyBullet: one drone left hovering 20 or 30 cm under
# another sinks along the same path in both simulators (height error 2 mm rms over 4 s).
DW_RESPONSE = 0.5


def downwash_accel(p, mult=None):
    """Downward acceleration (m/s^2) on each drone from all drones above it. p: (E,N,3).
    mult: optional (E,1,1) strength multiplier relative to the measured version (random-downwash training)."""
    dz = p[:, :, None, 2] - p[:, None, :, 2]          # [e, i, j] = height of i above j
    dxy = np.linalg.norm(p[:, :, None, :2] - p[:, None, :, :2], axis=-1)
    d = np.maximum(dz, DW_DZ_MIN)
    f = DW_SCALE * DW_C1 * (PROP_R / (4 * d)) ** 2 * np.exp(-0.5 * (dxy / (DW_C2 * d + DW_C3)) ** 2)
    f = np.where(dz > 0, f, 0.0)
    if mult is not None:
        f = f * mult
    return (DW_RESPONSE * f.sum(1) / MASS).astype(np.float32)   # sum over drones i above, per drone j


def pair_dists(p):
    d = np.linalg.norm(p[:, None] - p[:, :, None], axis=-1)
    N = p.shape[1]
    d[:, np.arange(N), np.arange(N)] = np.inf
    return d


class SimpleSwarm:
    MAXD = 4   # longest command delay held in the buffer, in policy steps

    def __init__(self, n_envs, n_drones, seed=0, dr=False, downwash=False, radius=None, layout="circle",
                 dw_rand=False):
        self.E, self.N = n_envs, n_drones
        self.downwash = downwash   # add the measured downwash push during training
        self.radius = radius       # circle radius for the swap layouts (None: the standard 0.75 m)
        self.layout = layout       # "circle" (standard) or "blocks" (constant crowding)
        self.dw_rand = dw_rand     # random downwash strength per episode, from measured up to the library's
        if dw_rand:
            self.downwash = True
        self.rng = np.random.default_rng(seed)
        self.dr = dr
        self.dt = 1.0 / CTRL_HZ
        self.sid = nominal_params()

    def _draw(self, lo, hi, shape):
        return self.rng.uniform(lo, hi, shape).astype(np.float32) if self.dr else np.ones(shape, np.float32)

    def reset(self, starts=None, goals=None):
        if starts is None:
            if self.layout == "blocks":
                starts, goals = sample_layouts_blocks(self.rng, self.E, self.N)
            else:
                starts, goals = (sample_layouts(self.rng, self.E, self.N) if self.radius is None
                                 else sample_layouts(self.rng, self.E, self.N, self.radius))
        # random-downwash training: strength log-uniform between the measured (x1) and the library's (x1/0.105)
        self.dw_mult = (np.exp(self.rng.uniform(0, np.log(1 / DW_SCALE_REL), (self.E, 1, 1))).astype(np.float32)
                        if self.dw_rand else None)
        self.p = starts.copy(); self.goals = goals.copy()
        self.v = np.zeros_like(self.p); self.acc = np.zeros_like(self.p)
        E, N = self.E, self.N
        xy, z = self.sid["xy"], self.sid["z"]
        self.w = xy["omega"] * self._draw(0.75, 1.25, (E, N, 1))
        self.zeta = xy["zeta"] * self._draw(0.7, 1.3, (E, N, 1))
        self.gxy = xy["gain"] * self._draw(0.85, 1.15, (E, N, 1))
        self.tau_z = z["tau_s"] * self._draw(0.6, 1.6, (E, N))
        self.gz = z["gain"] * self._draw(0.85, 1.15, (E, N))
        if self.dr:
            self.d_xy = self.rng.integers(max(0, xy["delay_steps"] - 1), xy["delay_steps"] + 2, (E, N))
            self.d_z = self.rng.integers(z["delay_steps"], z["delay_steps"] + 2, (E, N))
            self.noise = 0.01
        else:
            self.d_xy = np.full((E, N), xy["delay_steps"]); self.d_z = np.full((E, N), z["delay_steps"])
            self.noise = 0.0
        self.buf = np.zeros((self.MAXD + 1, E, N, 3), np.float32)   # buf[k] = command from k steps ago
        self.prev_a = np.zeros_like(self.p)
        self.t = 0
        self.dist = np.linalg.norm(self.goals - self.p, axis=-1)
        self.in_contact = pair_dists(self.p) < CONTACT_DIST
        return self.obs()

    def obs(self):
        return build_obs(self.p, self.v, self.goals, self.prev_a, self.rng, self.noise)

    def _advance(self, action):
        """Move every drone one policy step for a command in [-1,1] (shared by all tasks)."""
        self.buf = np.roll(self.buf, 1, axis=0); self.buf[0] = VMAX * action
        ei, ni = np.meshgrid(np.arange(self.E), np.arange(self.N), indexing="ij")
        u_xy = self.buf[self.d_xy, ei, ni, :2]
        u_z = self.buf[self.d_z, ei, ni, 2]
        sub = 4; h = self.dt / sub
        alz = 1.0 - np.exp(-self.dt / self.tau_z)
        for _ in range(sub):
            # horizontal: second-order response (can overshoot, like the real controller)
            self.acc[..., :2] += h * (self.w ** 2 * (self.gxy * u_xy - self.v[..., :2])
                                      - 2 * self.zeta * self.w * self.acc[..., :2])
            if "a_max" in self.sid["xy"]:   # optional fitted acceleration limit (sysid with SYSID_LIMITS=1)
                np.clip(self.acc[..., :2], -self.sid["xy"]["a_max"], self.sid["xy"]["a_max"], out=self.acc[..., :2])
            self.v[..., :2] += h * self.acc[..., :2]
            self.p[..., :2] += h * self.v[..., :2]
        # vertical: first-order lag
        dvz = alz * (self.gz * u_z - self.v[..., 2])
        if "a_up" in self.sid["z"]:        # optional fitted climb limit, set by the spare thrust
            dvz = np.minimum(dvz, self.sid["z"]["a_up"] * self.dt)
        self.v[..., 2] += dvz
        if self.downwash:
            self.v[..., 2] -= self.dt * downwash_accel(self.p, self.dw_mult)
        self.p[..., 2] += self.dt * self.v[..., 2]

    def step(self, action):
        """action: (E,N,3) in [-1,1]. Returns obs, reward (E,N), info."""
        action = np.clip(action, -1, 1).astype(np.float32)
        self._advance(action)
        self.t += 1
        dist = np.linalg.norm(self.goals - self.p, axis=-1)
        d = pair_dists(self.p)
        contact = d < CONTACT_DIST
        onsets = (contact & ~self.in_contact).sum(-1)      # new contacts per drone
        self.in_contact = contact
        near = np.clip((0.3 - d) / 0.15, 0, None).sum(-1)   # soft push-apart term
        reward = (10.0 * (self.dist - dist)
                  - 1.0 * contact.sum(-1)
                  - 0.5 * near
                  - 0.01 * (action ** 2).sum(-1)
                  - SMOOTH * ((action - self.prev_a) ** 2).sum(-1)
                  + 0.05 * (dist < 0.1))
        self.dist = dist
        self.prev_a = action
        done = self.t >= EP_STEPS
        return self.obs(), reward.astype(np.float32), {"onsets": onsets, "done": done, "dist": dist}
