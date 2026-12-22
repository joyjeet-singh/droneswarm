"""Fit the simple simulator's response to a single PyBullet Crazyflie.

One drone, alone, is flown in PyBullet with a sequence of random velocity
commands (a new command every 0.5 s). The simple simulator's response model,
    horizontal: command delay of d steps, then a second-order response
                (natural frequency w, damping z, gain g), which can overshoot
    vertical:   command delay of d steps, then a first-order lag (time tau, gain g)
is fitted by grid search to match PyBullet's velocities. This tunes the simple
simulator to ONE drone only, so any gap that grows with swarm size comes from
drones interacting, not from a poorly fitted single drone.

Writes sysid.json. Run:  python sysid_pybullet.py
Options (environment variables): SYSID_COND, the test condition to fit to (default no_downwash; for example
lowthrust_no); SYSID_CMD, the largest command in m/s (default 0.9); SYSID_OUT, the output file;
SYSID_Z0, the start height (default 1 m; set it higher for fast commands so the drone cannot reach the floor);
SYSID_LIMITS=1 also fits a horizontal acceleration limit and a climb-rate limit (written as a_max and a_up).
"""
import json, itertools, os, time
import numpy as np
from pyb_backend import PybSwarm
from scenario import CTRL_HZ

DT = 1.0 / CTRL_HZ


def pyb_trace(cmds):
    b = PybSwarm(1, os.environ.get("SYSID_COND", "no_downwash")); b.reset(np.array([[0.0, 0.0, float(os.environ.get("SYSID_Z0", 1.0))]]))
    vs = []
    for c in cmds:
        b.step_velocity(c[None]); vs.append(b.state()[1][0])
    b.close()
    return np.array(vs)


def sim2(u, w, z, g, d, sub=10, amax=np.inf):
    """Second-order response with delay, integrated in sub-steps."""
    v = 0.0; a = 0.0; out = []; h = DT / sub
    ud = np.concatenate([np.zeros(d), u])[:len(u)]
    for x in ud:
        for _ in range(sub):
            a += h * (w * w * (g * x - v) - 2 * z * w * a)
            a = min(max(a, -amax), amax)
            v += h * a
        out.append(v)
    return np.array(out)


def sim1(u, tau, g, d, aup=np.inf):
    v = 0.0; out = []; al = 1 - np.exp(-DT / tau)
    ud = np.concatenate([np.zeros(d), u])[:len(u)]
    for x in ud:
        v += min(al * (g * x - v), aup * DT); out.append(v)
    return np.array(out)


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(7)
    cmds = np.repeat(rng.uniform(-float(os.environ.get("SYSID_CMD", 0.9)), float(os.environ.get("SYSID_CMD", 0.9)), (40, 3)), CTRL_HZ // 2, axis=0)
    vs = pyb_trace(cmds)
    LIM = os.environ.get("SYSID_LIMITS", "0") == "1"
    AMAX = [np.inf, 2, 3, 4, 5, 6, 8, 10] if LIM else [np.inf]
    AUP = [np.inf, 1, 2, 3, 4, 6, 10] if LIM else [np.inf]
    GAINS = np.arange(0.6, 1.051, 0.025) if LIM else np.arange(0.85, 1.051, 0.025)
    # vectorised grid search: every parameter combination is simulated at once, per delay
    W, Z, G, A = [x.ravel() for x in np.meshgrid(np.arange(4, 20.1, 0.5), np.arange(0.2, 1.21, 0.05), GAINS, AMAX,
                                                indexing="ij")]
    best = None
    for d in range(0, 4):
        e = np.zeros(len(W))
        for ax in (0, 1):
            ud = np.concatenate([np.zeros(d), cmds[:, ax]])[:len(cmds)]
            v = np.zeros(len(W)); acc = np.zeros(len(W)); h = DT / 10
            for k, x in enumerate(ud):
                for _ in range(10):
                    acc = np.clip(acc + h * (W * W * (G * x - v) - 2 * Z * W * acc), -A, A)
                    v = v + h * acc
                e += (v - vs[k, ax]) ** 2 / (2 * len(ud))
        i = int(np.argmin(e))
        if best is None or e[i] < best[0]:
            best = (float(e[i]), W[i], Z[i], G[i], d, A[i])
    T, G2, U = [x.ravel() for x in np.meshgrid(np.arange(0.02, 0.4, 0.01), GAINS, AUP, indexing="ij")]
    bz = None
    for d in range(0, 4):
        ud = np.concatenate([np.zeros(d), cmds[:, 2]])[:len(cmds)]
        v = np.zeros(len(T)); al = 1 - np.exp(-DT / T); e = np.zeros(len(T))
        for k, x in enumerate(ud):
            v = v + np.minimum(al * (G2 * x - v), U * DT)
            e += (v - vs[k, 2]) ** 2 / len(ud)
        i = int(np.argmin(e))
        if bz is None or e[i] < bz[0]:
            bz = (float(e[i]), T[i], G2[i], d, U[i])
    out = dict(xy=dict(omega=float(best[1]), zeta=float(best[2]), gain=float(best[3]), delay_steps=int(best[4]),
                       rms_error_mps=float(np.sqrt(best[0])), **({"a_max": float(best[5])} if np.isfinite(best[5]) else {})),
               z=dict(tau_s=float(bz[1]), gain=float(bz[2]), delay_steps=int(bz[3]), rms_error_mps=float(np.sqrt(bz[0])), **({"a_up": float(bz[4])} if np.isfinite(bz[4]) else {})),
               fit_seconds=round(time.time() - t0, 1), condition=os.environ.get("SYSID_COND", "no_downwash"),
               max_cmd=float(os.environ.get("SYSID_CMD", 0.9)))
    json.dump(out, open(os.environ.get("SYSID_OUT", "sysid.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
