"""The simple training simulator, extended to the three new tasks (see tasks.py).

Same drone response as simple_sim.SimpleSwarm (fitted to one PyBullet drone);
only the goals, the extra observations, the scripted evader and the reward change.
Pillars are not solid here: flying into one is only penalised.
"""
import numpy as np
from simple_sim import SimpleSwarm, build_obs, pair_dists, SMOOTH
from scenario import EP_STEPS, CONTACT_DIST, VMAX
import tasks as T


class TaskSwarm(SimpleSwarm):
    def __init__(self, n_envs, n_drones, task, seed=0, dr=False):
        super().__init__(n_envs, n_drones, seed=seed, dr=dr)
        self.task = task

    def reset(self, L=None):
        self.L = L if L is not None else T.make_layout(self.task, self.rng, self.E, self.N)
        self.goals, self.gv = T.goals_at(self.L, 0, self.L["starts"], np.zeros_like(self.L["starts"]))
        super().reset(self.L["starts"], self.goals)
        return self.obs()

    def obs(self):
        s, nb, m = build_obs(self.p, self.v, self.goals, self.prev_a, self.rng, self.noise)
        x = T.extra_obs(self.L, self.p, self.gv)
        return np.concatenate([s, x], -1), nb, m

    def step(self, action):
        action = np.clip(action, -1, 1).astype(np.float32)
        if self.task == "chase":
            action = action.copy(); action[:, 1] = T.evader_cmd(self.L, self.t, self.p) / VMAX
        p_prev = self.p.copy()
        self._advance(action)
        self.t += 1
        goals, gv = T.goals_at(self.L, self.t, self.p, self.v)
        before = np.linalg.norm(goals - p_prev, axis=-1)   # progress toward where the goal is now
        dist = np.linalg.norm(goals - self.p, axis=-1)
        d = pair_dists(self.p)
        contact = d < CONTACT_DIST
        onsets = (contact & ~self.in_contact).sum(-1)
        self.in_contact = contact
        r = (- 0.01 * (action ** 2).sum(-1) - SMOOTH * ((action - self.prev_a) ** 2).sum(-1))
        if self.task == "chase":
            r += 10.0 * (before - dist) + 0.5 * (dist < T.C_CATCH) - 1.0 * contact.sum(-1) \
                 - 0.5 * np.clip((0.2 - d) / 0.05, 0, 1).sum(-1)
        else:
            near = np.clip((0.3 - d) / 0.15, 0, None).sum(-1)
            r += 10.0 * (before - dist) - 1.0 * contact.sum(-1) - 0.5 * near + 0.05 * (dist < 0.1)
            if self.task == "formation":
                r -= 0.05 * dist
            if self.task == "obstacles":
                pd = T.pillar_dists(self.L, self.p)
                r -= 1.0 * (pd < T.DRONE_RADIUS).sum(-1) + 0.5 * np.clip((0.25 - pd) / 0.15, 0, None).sum(-1)
        self.goals, self.gv, self.dist = goals, gv, dist
        self.prev_a = action
        return self.obs(), r.astype(np.float32), {"onsets": onsets, "done": self.t >= EP_STEPS, "dist": dist}
