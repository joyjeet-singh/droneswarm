"""Three new tasks, defined once and used by both simulators.

  formation  N drones start scattered on a rough grid and must form a flat ring,
             then hold it while the ring's centre glides 1.5 m in a random direction.
  chase      one learned pursuer must catch a scripted evader (get within 0.3 m
             without touching) inside a 2.4 m box. The evader flees and dodges
             sideways; it is slower (about 0.65 m/s against 1 m/s).
  obstacles  the original circle swap, with 3 thin vertical pillars near the
             middle that every path has to get round.

Everything here is NumPy over a leading "env" axis, so training (many envs at
once) and scoring (one env at a time, in either simulator) call the same code.
"""
import numpy as np
from scenario import sample_layouts, CTRL_HZ, EP_STEPS, CONTACT_DIST, VMAX

DT = 1.0 / CTRL_HZ
# formation
F_WAIT_S, F_SPEED, F_HEIGHT = 2.0, 0.25, 1.0
F_HOLD_FROM = EP_STEPS // 2            # formation error is scored over the last 4 s
F_OK = 0.15                            # metres: mean error that counts as holding the slot
# chase
C_BOX, C_CATCH, C_EVADE_SPEED = 1.2, 0.30, 0.55
C_JINK, C_JINK_PERIOD = 0.35, 1.5
# obstacles
P_N, P_RADIUS, P_HEIGHT = 3, 0.08, 3.0
DRONE_RADIUS = 0.06                    # the Crazyflie's collision cylinder in gym-pybullet-drones

SELF_DIM = {"swap": 9, "formation": 12, "chase": 12, "obstacles": 15}


def learners(task, n):
    return np.array([0]) if task == "chase" else np.arange(n)


def make_layout(task, rng, E, n):
    L = {"task": task}
    if task == "obstacles":
        L["starts"], L["goals"] = sample_layouts(rng, E, n)
        th0 = rng.uniform(0, 2 * np.pi, (E, 1))
        th = th0 + 2 * np.pi * np.arange(P_N) / P_N + rng.uniform(-0.3, 0.3, (E, P_N))
        r = rng.uniform(0.2, 0.45, (E, P_N))
        L["pillars"] = np.stack([r * np.cos(th), r * np.sin(th)], -1).astype(np.float32)
    elif task == "formation":
        side = int(np.ceil(np.sqrt(n)))
        gx, gy = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
        grid = np.stack([gx.ravel(), gy.ravel()], -1)[:n] * 0.6
        grid = grid - grid.mean(0)
        xy = grid[None] + rng.uniform(-0.12, 0.12, (E, n, 2))
        z = F_HEIGHT + rng.uniform(-0.2, 0.2, (E, n, 1))
        L["starts"] = np.concatenate([xy, z], -1).astype(np.float32)
        R = max(0.4, 0.55 * n / (2 * np.pi))
        rot = rng.uniform(0, 2 * np.pi, (E, 1))
        sang = 2 * np.pi * np.arange(n)[None] / n + rot                     # slot angles
        dang = np.arctan2(xy[..., 1], xy[..., 0])                           # drone angles
        # give each drone the slot at the same rank by angle, so paths rarely cross
        sang_sorted = np.sort(np.mod(sang, 2 * np.pi), -1)
        start = np.argsort(np.argsort(np.mod(dang, 2 * np.pi), -1), -1)
        a = np.take_along_axis(sang_sorted, start, -1)
        L["slots"] = np.stack([R * np.cos(a), R * np.sin(a), np.zeros_like(a)], -1).astype(np.float32)
        h = rng.uniform(0, 2 * np.pi, E)
        L["dir"] = np.stack([np.cos(h), np.sin(h), np.zeros(E)], -1).astype(np.float32)[:, None]
    elif task == "chase":
        assert n == 2
        pp = rng.uniform(-0.9, 0.9, (E, 2))
        ang = rng.uniform(0, 2 * np.pi, E)
        pe = np.clip(pp + 1.5 * np.stack([np.cos(ang), np.sin(ang)], -1), -C_BOX + 0.1, C_BOX - 0.1)
        z = 1.0 + rng.uniform(-0.15, 0.15, (E, 2, 1))
        L["starts"] = np.concatenate([np.stack([pp, pe], 1), z], -1).astype(np.float32)
        L["phase"] = rng.uniform(0, 2 * np.pi, E).astype(np.float32)
        L["side"] = rng.choice([-1.0, 1.0], E).astype(np.float32)
    else:
        raise ValueError(task)
    return L


def goals_at(L, t, p, v):
    """Goals and goal velocities (E,N,3) at policy step t, given positions and velocities."""
    task = L["task"]
    if task == "obstacles":
        return L["goals"], np.zeros_like(p)
    if task == "formation":
        moving = max(0.0, t * DT - F_WAIT_S)
        c = F_SPEED * moving * L["dir"] + np.array([0, 0, F_HEIGHT], np.float32)
        gv = (F_SPEED if t * DT >= F_WAIT_S else 0.0) * np.repeat(L["dir"], p.shape[1], 1)
        return (L["slots"] + c).astype(np.float32), gv.astype(np.float32)
    if task == "chase":
        g = np.repeat(p[:, 1:2], 2, 1)       # both "aim" at the evader; only the pursuer learns
        gv = np.repeat(v[:, 1:2], 2, 1)
        return g.astype(np.float32), gv.astype(np.float32)


def extra_obs(L, p, gv):
    task = L["task"]
    if task in ("formation", "chase"):
        return gv
    if task == "obstacles":
        rel = L["pillars"][:, None] - p[:, :, None, :2]                       # (E,N,P,2)
        d = np.linalg.norm(rel, axis=-1)
        idx = np.argsort(d, -1)[..., :2]
        near = np.take_along_axis(rel, idx[..., None], 2)                    # two nearest
        nd = np.linalg.norm(near, axis=-1, keepdims=True)
        near = near * np.minimum(1.0, 1.5 / np.maximum(nd, 1e-6))
        near = np.concatenate([near, np.zeros_like(near[..., :1])], -1)
        return near.reshape(p.shape[0], p.shape[1], 6).astype(np.float32)
    return None


def evader_cmd(L, t, p):
    """Scripted evader velocity in m/s, (E,3): flee, dodge sideways, stay in the box and at 1 m."""
    away = p[:, 1, :2] - p[:, 0, :2]
    away = away / np.maximum(np.linalg.norm(away, axis=-1, keepdims=True), 1e-6)
    perp = np.stack([-away[:, 1], away[:, 0]], -1) * L["side"][:, None]
    s = np.sign(np.sin(2 * np.pi * t * DT / C_JINK_PERIOD + L["phase"]))[:, None]
    vxy = C_EVADE_SPEED * away + C_JINK * s * perp
    over = np.clip(np.abs(p[:, 1, :2]) - (C_BOX - 0.3), 0, None) * np.sign(p[:, 1, :2])
    vxy = vxy - 3.0 * over
    sp = np.linalg.norm(vxy, axis=-1, keepdims=True)
    vxy = vxy * np.minimum(1.0, 0.8 / np.maximum(sp, 1e-6))
    vz = np.clip(1.5 * (1.0 - p[:, 1, 2]), -0.5, 0.5)
    return np.concatenate([vxy, vz[:, None]], -1).astype(np.float32)


def pillar_dists(L, p):
    """Horizontal distance from each drone to each pillar's surface, (E,N,P)."""
    rel = L["pillars"][:, None] - p[:, :, None, :2]
    return np.linalg.norm(rel, axis=-1) - P_RADIUS


class Scorer:
    """Per-episode scores for one env (E=1), the same in both simulators."""

    def __init__(self, L, n):
        self.L, self.n, self.task = L, n, L["task"]
        self.onsets = 0; self.in_c = None
        self.err = []; self.hit = np.zeros(n, bool); self.caught_at = None

    def step(self, t, p, goals):
        from simple_sim import pair_dists
        c = pair_dists(p[None])[0] < CONTACT_DIST
        if self.in_c is not None:
            self.onsets += int((c & ~self.in_c).sum())
        self.in_c = c
        if self.task == "formation" and t >= F_HOLD_FROM:
            self.err.append(np.linalg.norm(goals - p, axis=-1))
        if self.task == "obstacles":
            self.hit |= pillar_dists(self.L, p[None])[0].min(-1) < DRONE_RADIUS
        if self.task == "chase" and self.caught_at is None:
            if np.linalg.norm(p[0] - p[1]) < C_CATCH:
                self.caught_at = t * DT

    def result(self, p, goals, crashed):
        minutes = EP_STEPS / CTRL_HZ / 60
        out = dict(crashed=float(crashed.mean()))
        if self.task == "formation":
            e = np.mean(self.err, 0)
            out.update(success=float(((e < F_OK) & ~crashed).mean()), hold_err=float(e.mean()),
                       coll=self.onsets / self.n / minutes)
        elif self.task == "obstacles":
            dist = np.linalg.norm(goals - p, axis=-1)
            ok = (dist < 0.2) & ~crashed & ~self.hit
            out.update(success=float(ok.mean()), hit=float(self.hit.mean()),
                       coll=self.onsets / self.n / minutes, final_dist=float(dist.mean()))
        elif self.task == "chase":
            caught = self.caught_at is not None
            out.update(success=float(caught and not crashed.any()), caught=float(caught),
                       time_to_catch=self.caught_at, touched=float(self.onsets > 0),
                       pursuer_crashed=float(crashed[0]), evader_crashed=float(crashed[1]))
        return out
