"""PyBullet stand-in for real flight, from gym-pybullet-drones (MIT licence).

Each drone gets a velocity command from the policy 24 times a second. A
cascaded PID controller from gym-pybullet-drones (DSLPIDControl) turns that
into motor speeds 48 times a second, and PyBullet steps the full rigid-body
physics 240 times a second with ground effect, drag and downwash switched on.
Drones are solid bodies here, so they can physically hit each other and fall.
"""
import numpy as np
import pybullet as pb
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel, Physics


class DownwashAviary(CtrlAviary):
    """CtrlAviary with ground effect, drag, and a choice of downwash strength.

    The library's downwash formula grows with 1 / (vertical distance)^2 and has no
    upper limit: at 5 cm it pushes down with about 115 times the drone's weight,
    at 20 cm about 7 times. A Crazyflie's motors give only about 2.25 times its
    weight, so any close crossing is a certain crash. CAP sets the most it may
    push, in drone body weights: 0 switches downwash off, 1 keeps it strong but
    survivable, None leaves the library's formula as it is.
    """
    CAP = None      # most push per drone above, in drone weights (None: no limit)
    SCALE = None    # multiply the library's strength (None: as shipped)
    DZ_MIN = 0.0    # treat height differences below this as this (removes the blow-up near level flight)

    def _downwash(self, nth_drone):
        if self.CAP is None and self.SCALE is None:
            return super()._downwash(nth_drone)
        if self.CAP == 0:
            return
        cap = np.inf if self.CAP is None else self.CAP * self.M * self.G
        k = 1.0 if self.SCALE is None else self.SCALE
        for i in range(self.NUM_DRONES):
            delta_z = self.pos[i, 2] - self.pos[nth_drone, 2]
            delta_xy = np.linalg.norm(np.array(self.pos[i, 0:2]) - np.array(self.pos[nth_drone, 0:2]))
            if delta_z > 0 and delta_xy < 10:
                dz = max(delta_z, self.DZ_MIN)
                alpha = k * self.DW_COEFF_1 * (self.PROP_RADIUS / (4 * dz)) ** 2
                beta = self.DW_COEFF_2 * dz + self.DW_COEFF_3
                f = min(cap, alpha * np.exp(-.5 * (delta_xy / beta) ** 2))
                pb.applyExternalForce(self.DRONE_IDS[nth_drone], 4, forceObj=[0, 0, -f],
                                      posObj=[0, 0, 0], flags=pb.LINK_FRAME,
                                      physicsClientId=self.CLIENT)


class SpreadingWake(DownwashAviary):
    """A wake that widens as it travels down, fitted to the two direct measurements.

    Push on a drone directly below, as a function of the height gap dz (piecewise linear):
      0.35 of the drone's weight for dz up to 13 cm (Kiran et al.: 35% of hover thrust lost at 13 cm),
      0.088 N (9 g-force) at 30 cm (Shi et al.), and nothing from 62 cm (Kiran et al.: the loss is gone by then).
    Off the axis it falls as a Gaussian of horizontal distance with standard deviation 4 cm + 0.1 dz, so the wake
    is about the frame's size at the drone and widens by the spreading rate typical of a turbulent jet. The
    spreading rate is an assumption, not a measurement.
    """
    def _downwash(self, nth_drone):
        w13 = 0.35 * self.M * self.G
        for i in range(self.NUM_DRONES):
            dz = self.pos[i, 2] - self.pos[nth_drone, 2]
            dxy = np.linalg.norm(np.array(self.pos[i, 0:2]) - np.array(self.pos[nth_drone, 0:2]))
            if dz <= 0 or dz >= 0.62:
                continue
            p = np.interp(dz, [0.0, 0.13, 0.30, 0.62], [w13, w13, 0.009 * 9.81, 0.0])
            f = p * np.exp(-0.5 * (dxy / (0.04 + 0.1 * dz)) ** 2)
            pb.applyExternalForce(self.DRONE_IDS[nth_drone], 4, forceObj=[0, 0, -f], posObj=[0, 0, 0],
                                  flags=pb.LINK_FRAME, physicsClientId=self.CLIENT)


class NoDownwash(DownwashAviary):
    CAP = 0


class CappedDownwash(DownwashAviary):
    CAP = 1.0


# Scaled so that one drone 30 cm straight above another pushes it down with 9 g-force
# (0.088 N), the value Shi et al. report for two Crazyflies (Neural-Swarm, ICRA 2020),
# against 0.84 N for the library's formula; height gaps under 10 cm count as 10 cm.
MEASURED_SCALE = 0.009 * 9.81 / (2267.18 * (2.31348e-2 / (4 * 0.30)) ** 2)


class MeasuredDownwash(DownwashAviary):
    SCALE = MEASURED_SCALE
    DZ_MIN = 0.10


# The three stand-ins for real flight used in this study (all with ground effect and drag).
CONDITIONS = {
    "no_downwash": (NoDownwash, Physics.PYB_GND_DRAG_DW),
    "capped_downwash": (CappedDownwash, Physics.PYB_GND_DRAG_DW),
    "measured_downwash": (MeasuredDownwash, Physics.PYB_GND_DRAG_DW),
    "library_downwash": (DownwashAviary, Physics.PYB_GND_DRAG_DW),
}


def _variant(name, scale=None, cap=None, dz_min=0.0, thrust2weight=None, attitude_first=False, base=None):
    """A DownwashAviary with its own downwash strength and, optionally, another thrust-to-weight ratio.

    attitude_first: when a motor would exceed its maximum, lower all four motors by the same amount instead of
    clipping that motor alone, which keeps the turning moments and gives up height first. The Crazyflie
    firmware moved to this rule (bitcraze/crazyflie-firmware pull request 1147); the library's PID clips each
    motor on its own.
    """
    base = base or DownwashAviary
    attrs = dict(SCALE=scale, CAP=cap, DZ_MIN=dz_min, T2W=thrust2weight, ATTITUDE_FIRST=attitude_first)
    if thrust2weight is not None:
        def __init__(self, *a, **k):
            base.__init__(self, *a, **k)
            # the controller's motor commands are clipped to MAX_RPM, which sets the most thrust a drone has
            self.MAX_RPM = np.sqrt(thrust2weight * self.GRAVITY / (4 * self.KF))
        attrs["__init__"] = __init__
    return type(name, (base,), attrs)


# Added for the review (20 Dec 2026):
#  - dw_kXXX: the library's formula times k (relative to the library), height gaps under 10 cm counted as 10 cm.
#    k = 0.105 is measured_downwash; dw_k100 is the library's strength without its blow-up near level flight.
#  - lowthrust_*: thrust-to-weight 1.4 (a stock Crazyflie: 48 g of thrust for 34 g, Shi et al. 2020)
#    instead of the model's 2.25.
for _k in (0.2, 0.35, 0.6, 1.0):
    CONDITIONS[f"dw_k{int(round(_k*100)):03d}"] = (_variant(f"DwK{int(_k*100)}", scale=_k, dz_min=0.10),
                                                   Physics.PYB_GND_DRAG_DW)
#  - fitted_downwash: the measured version, but never more than 0.35 drone weights per drone above. Kiran,
#    Ayanian and Breuer (arXiv 2507.09463) measured a Crazyflie stacked 13 cm under another losing 35% of
#    its hover thrust, so near the drone the push is far weaker than the 1/dz^2 formula gives.
CONDITIONS["fitted_downwash"] = (_variant("Fitted", scale=MEASURED_SCALE, cap=0.35, dz_min=0.10), Physics.PYB_GND_DRAG_DW)
CONDITIONS["lowthrust_no"] = (_variant("LowNo", cap=0, thrust2weight=1.4), Physics.PYB_GND_DRAG_DW)
CONDITIONS["lowthrust_measured"] = (_variant("LowMeas", scale=MEASURED_SCALE, dz_min=0.10, thrust2weight=1.4),
                                    Physics.PYB_GND_DRAG_DW)
CONDITIONS["lowthrust_library"] = (_variant("LowLib", thrust2weight=1.4), Physics.PYB_GND_DRAG_DW)
# Added for the third review (20 Dec 2026):
#  - thrust_TT_*: thrust-to-weight 1.7, 2.0 and 2.6 (2.25 is the model's own; 1.4 is lowthrust_*).
#  - *_af: the same with the attitude-first motor rule (see _variant).
#  - spreading_wake: SpreadingWake above.
for _t in (1.7, 2.0, 2.6):
    CONDITIONS[f"thrust_{int(round(_t*10))}_no"] = (_variant(f"T{_t}No", cap=0, thrust2weight=_t), Physics.PYB_GND_DRAG_DW)
    CONDITIONS[f"thrust_{int(round(_t*10))}_measured"] = (_variant(f"T{_t}Mea", scale=MEASURED_SCALE, dz_min=0.10,
                                                                   thrust2weight=_t), Physics.PYB_GND_DRAG_DW)
CONDITIONS["no_downwash_af"] = (_variant("NoAF", cap=0, attitude_first=True), Physics.PYB_GND_DRAG_DW)
CONDITIONS["lowthrust_no_af"] = (_variant("LowNoAF", cap=0, thrust2weight=1.4, attitude_first=True), Physics.PYB_GND_DRAG_DW)
CONDITIONS["lowthrust_measured_af"] = (_variant("LowMeaAF", scale=MEASURED_SCALE, dz_min=0.10, thrust2weight=1.4,
                                                attitude_first=True), Physics.PYB_GND_DRAG_DW)
CONDITIONS["spreading_wake"] = (SpreadingWake, Physics.PYB_GND_DRAG_DW)


class PybSwarm:
    def __init__(self, n_drones, condition="no_downwash", ctrl_hz=24):
        self.n = n_drones
        self.cls, self.physics = CONDITIONS[condition]
        self.ctrl_hz = ctrl_hz
        self.inner_hz = 48   # PID rate, the gym-pybullet-drones default
        self.repeat = self.inner_hz // ctrl_hz
        self.env = None

    def reset(self, starts):
        """starts: (n, 3) array of positions."""
        if self.env is not None:
            self.env.close()
        self.env = self.cls(drone_model=DroneModel.CF2X, num_drones=self.n,
                              initial_xyzs=np.asarray(starts, dtype=float),
                              initial_rpys=np.zeros((self.n, 3)),
                              physics=self.physics, pyb_freq=240, ctrl_freq=self.inner_hz,
                              gui=False, record=False, obstacles=False, user_debug_gui=False)
        self.env.reset()
        self.ctrl = [DSLPIDControl(drone_model=DroneModel.CF2X) for _ in range(self.n)]
        c0 = self.ctrl[0]
        # the most each motor may turn: the environment's own limit (set by the thrust-to-weight ratio)
        self.rpm_max = min(self.env.MAX_RPM, np.inf)
        self.rpm_min = c0.PWM2RPM_SCALE * c0.MIN_PWM + c0.PWM2RPM_CONST
        self.attitude_first = getattr(self.env, "ATTITUDE_FIRST", False)
        if getattr(self.env, "T2W", None) is not None or self.attitude_first:
            for c in self.ctrl:
                # let the controller ask for up to the environment's limit (the PID's own cap equals the
                # model's 2.25 thrust-to-weight), or without a cap when the attitude-first rule does the capping
                c.MAX_PWM = 1e12 if self.attitude_first else (self.env.MAX_RPM - c.PWM2RPM_CONST) / c.PWM2RPM_SCALE
        self.crashed = np.zeros(self.n, dtype=bool)

    def add_pillars(self, xy, radius, height):
        """Fixed vertical cylinders (obstacle task). Call after reset()."""
        cid = self.env.CLIENT
        col = pb.createCollisionShape(pb.GEOM_CYLINDER, radius=radius, height=height, physicsClientId=cid)
        for x, y in np.asarray(xy, dtype=float):
            pb.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                               basePosition=[x, y, height / 2], physicsClientId=cid)

    def _states(self):
        return [self.env._getDroneStateVector(i) for i in range(self.n)]

    def state(self):
        s = self._states()
        p = np.array([x[0:3] for x in s], dtype=np.float32)
        v = np.array([x[10:13] for x in s], dtype=np.float32)
        return p, v

    def step_velocity(self, vcmd):
        """vcmd: (n, 3) desired velocities in m/s. Advances one policy step."""
        for _ in range(self.repeat):
            s = self._states()
            act = np.zeros((self.n, 4))
            for i in range(self.n):
                if self.crashed[i]:
                    continue   # a crashed drone's motors are cut
                act[i], _, _ = self.ctrl[i].computeControl(
                    control_timestep=self.env.CTRL_TIMESTEP,
                    cur_pos=s[i][0:3], cur_quat=s[i][3:7], cur_vel=s[i][10:13],
                    cur_ang_vel=s[i][13:16], target_pos=s[i][0:3],
                    target_rpy=np.zeros(3), target_vel=vcmd[i])
                if self.attitude_first and act[i].max() > self.rpm_max:
                    act[i] = np.clip(act[i] - (act[i].max() - self.rpm_max), self.rpm_min, self.rpm_max)
            self.env.step(act)
        s = self._states()
        for i in range(self.n):
            z, roll, pitch = s[i][2], s[i][7], s[i][8]
            if z < 0.1 or abs(roll) > 1.2 or abs(pitch) > 1.2:
                self.crashed[i] = True

    def close(self):
        if self.env is not None:
            self.env.close(); self.env = None
