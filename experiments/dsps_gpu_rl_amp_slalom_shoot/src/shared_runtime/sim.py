"""Standalone Q1 DSPS plant runner and deployable onboard sensor boundary."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
import sys

import mujoco
import numpy as np

from finish_referee import JOINT_FINISH_REFEREE, LEGACY_REFEREE, score_at_finish

REPO = Path(__file__).resolve().parents[4]
ROOT = Path(__file__).resolve().parents[1]

STEPS = 725
DT = 0.02
SUBSTEPS = 10
HISTORY = 5
BODY_DIM = 50
IMAGE_SIDE = 32
CAMERA_INTERVAL = 2
ACTION_SCALE = 0.5

# Exact Q1 actuator parameters (matching MuJoCo Warp GPU plant & Q1.yaml)
KP_NOMINAL = np.array([
    40., 40., 40., 40., 20., 10.,
    40., 40., 40., 40., 20., 10.,
    80., 80.,
    80., 80., 80., 80., 80., 80., 80., 80.,
], dtype=np.float64)
KD_NOMINAL = np.array([
    1., 1., 1., 1., 1., 1.,
    1., 1., 1., 1., 1., 1.,
    2., 2.,
    2., 2., 2., 2., 2., 2., 2., 2.,
], dtype=np.float64)
TORQUE_PEAK = np.array([
    34., 34., 34., 34., 21., 21.,
    34., 34., 34., 34., 21., 21.,
    34., 34.,
    21., 21., 21., 21., 21., 21., 21., 21.,
], dtype=np.float64)
TORQUE_KNEE = np.array([
    7.5, 7.5, 7.5, 7.5, 8., 8.,
    7.5, 7.5, 7.5, 7.5, 8., 8.,
    7.5, 7.5,
    8., 8., 8., 8., 8., 8., 8., 8.,
], dtype=np.float64)
TORQUE_CUTOFF = np.array([
    17., 17., 17., 17., 16., 16.,
    17., 17., 17., 17., 16., 16.,
    17., 17.,
    16., 16., 16., 16., 16., 16., 16., 16.,
], dtype=np.float64)
CTRL_LIMIT = np.array([
    36., 36., 36., 36., 22., 22.,
    36., 36., 36., 36., 22., 22.,
    36., 36.,
    22., 22., 22., 22., 22., 22., 22., 22.,
], dtype=np.float64)
TORQUE_SLOPE = TORQUE_PEAK / (TORQUE_CUTOFF - TORQUE_KNEE)

POLES_XY = np.array([
    [-2.000, 2.418],
    [ 0.024, 2.546],
    [ 1.839, 2.517],
], dtype=np.float64)


def _load_nominal_start() -> tuple[np.ndarray, np.ndarray]:
    ref_path = REPO / "experiments/dsps_multistep_tvlqr_dagger/results/nominal_reference.npz"
    with np.load(ref_path, allow_pickle=False) as z:
        return np.asarray(z["qpos_ref"][0], dtype=np.float64), np.asarray(z["qvel_ref"][0], dtype=np.float64)


def _yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = map(float, q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class _StandaloneEnv:
    """Minimal MuJoCo scene container matching the historical Q1Runner.env interface."""

    def __init__(self, plant_dir: Path, xml_name: str = "field-imu.xml"):
        plant_dir = Path(plant_dir)
        xml = plant_dir / xml_name
        if not xml.is_file():
            xml = plant_dir / "field.xml"
        if not xml.is_file():
            raise FileNotFoundError(
                f"Cannot find {xml_name} or field.xml in {plant_dir}. "
                "Run `bash scripts/setup_upstream_assets.sh /path/to/master_project_q1_robot_soccer` first."
            )
        self.xml = xml
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)

        # Actuator joint indices (22 actuated DoFs)
        jids = [int(self.m.actuator_trnid[i, 0]) for i in range(self.m.nu)]
        self.qj = np.array([int(self.m.jnt_qposadr[j]) for j in jids], dtype=np.int32)
        self.vj = np.array([int(self.m.jnt_dofadr[j]) for j in jids], dtype=np.int32)
        self.pelvis = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.ball = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
        if self.ball < 0:
            # Fallback to soccer ball geom name in field-imu.xml
            for g in range(self.m.ngeom):
                bname = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, int(self.m.geom_bodyid[g])) or ""
                if "ball" in bname.lower():
                    self.ball = g
                    break
        ball_body = int(self.m.geom_bodyid[self.ball])
        ball_jnt = int(self.m.body_jntadr[ball_body])
        self.ballq = int(self.m.jnt_qposadr[ball_jnt])
        self.ballv = int(self.m.jnt_dofadr[ball_jnt])
        self.floor = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if self.floor < 0:
            self.floor = 0

        # Classify collision geoms for contact telemetry (1=left foot, 2=right foot, 3=other robot, 4=pole)
        self.geom_class = np.zeros(self.m.ngeom, dtype=np.int32)
        self.poles = []
        for g in range(self.m.ngeom):
            gname = (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
            b = int(self.m.geom_bodyid[g])
            bname = (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
            if "course_pole" in gname:
                self.geom_class[g] = 4
                self.poles.append(g)
                continue
            # Walk up parent chain to check if attached to pelvis
            cur = b
            under_pelvis = False
            while cur > 0:
                if cur == self.pelvis:
                    under_pelvis = True
                    break
                cur = int(self.m.body_parentid[cur])
            if under_pelvis:
                if "left_ankle_roll" in bname or "left_foot" in bname:
                    self.geom_class[g] = 1
                elif "right_ankle_roll" in bname or "right_foot" in bname:
                    self.geom_class[g] = 2
                else:
                    self.geom_class[g] = 3

        self.ctrl = np.zeros(self.m.nu, dtype=np.float64)
        self.zero = np.zeros(self.m.nu, dtype=np.float64)
        self.source = SimpleNamespace(zero=self.zero, action_scale=ACTION_SCALE)
        self.qpos0, self.qvel0 = _load_nominal_start()
        self.original_case = SimpleNamespace(qpos=self.qpos0[None, :], poles_xy=POLES_XY)
        self.metadata = {"scene_sha256": hashlib.sha256(xml.read_bytes()).hexdigest()}


class Q1Runner:
    """Deterministic 50 Hz -> 500 Hz MuJoCo stepper with exact Q1 speed-torque PD bounds."""

    def __init__(self, plant_dir: str | Path, xml_name: str = "field-imu.xml"):
        self.env = _StandaloneEnv(Path(plant_dir), xml_name=xml_name)
        self.ballq = int(self.env.ballq)
        self.ballv = int(self.env.ballv)
        self.weight = float(
            -self.env.m.body_mass[self.env.m.geom_bodyid[self.env.ball]] * self.env.m.opt.gravity[2]
        )

    def reset(self, offset=(0.285, 0.025)):
        self.env.d = mujoco.MjData(self.env.m)
        d = self.env.d
        d.qpos[:] = self.env.qpos0
        d.qvel[:] = self.env.qvel0
        # Place ball at exact forward/left offset from frame-0 robot heading
        off = np.asarray(offset, dtype=np.float64)
        yaw = _yaw_from_quat(d.qpos[3:7])
        c, s = math.cos(yaw), math.sin(yaw)
        d.qpos[self.ballq] = d.qpos[0] + c * off[0] - s * off[1]
        d.qpos[self.ballq + 1] = d.qpos[1] + s * off[0] + c * off[1]
        d.qpos[self.ballq + 2] = 0.10
        d.qpos[self.ballq + 3 : self.ballq + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[self.ballv : self.ballv + 6] = 0.0
        mujoco.mj_forward(self.env.m, d)

    def step(self, ctrl):
        c = np.asarray(ctrl, dtype=np.float64)
        if c.shape != (22,) or not np.isfinite(c).all():
            raise ValueError("expected 22 finite joint ctrl values")
        env = self.env
        m, d = env.m, env.d
        env.ctrl[:] = c
        target = env.zero + ACTION_SCALE * c

        phys = np.zeros((SUBSTEPS, 17), dtype=np.float64)
        shoe = np.zeros((SUBSTEPS, 2, 3), dtype=np.float64)
        floor_z = np.zeros(SUBSTEPS, dtype=np.float64)
        force = np.zeros(6, dtype=np.float64)

        for s in range(SUBSTEPS):
            # Record pre-step kinematics at start of 2 ms substep
            t0 = float(d.time)
            bx, by = float(d.qpos[self.ballq]), float(d.qpos[self.ballq + 1])
            bvx, bvy = float(d.qvel[self.ballv]), float(d.qvel[self.ballv + 1])
            rx, ry = float(d.qpos[0]), float(d.qpos[1])

            q = d.qpos[env.qj]
            v = d.qvel[env.vj]
            torque = KP_NOMINAL * (target - q) - KD_NOMINAL * v
            lo = np.clip(-TORQUE_PEAK - TORQUE_SLOPE * (v + TORQUE_KNEE), -TORQUE_PEAK, 0.0)
            hi = np.clip(TORQUE_PEAK - TORQUE_SLOPE * (v - TORQUE_KNEE), 0.0, TORQUE_PEAK)
            d.ctrl[:] = np.clip(np.clip(torque, lo, hi), -CTRL_LIMIT, CTRL_LIMIT)
            mujoco.mj_step(m, d)

            foot_mask = 0
            nonfoot_ball = 0
            pole_hit = 0
            left_sup = 0
            right_sup = 0
            for i in range(d.ncon):
                con = d.contact[i]
                if con.dist > 0.0 or con.efc_address < 0:
                    continue
                # Same contact filter as shadow_dynamics_v2.cc.
                mujoco.mj_contactForce(m, d, i, force)
                if force[0] <= 0.05:
                    continue
                g1, g2 = int(con.geom1), int(con.geom2)
                c1, c2 = int(env.geom_class[g1]), int(env.geom_class[g2])
                if (c1 in (1, 2, 3) and c2 == 4) or (c2 in (1, 2, 3) and c1 == 4):
                    pole_hit = 1
                if g1 == env.floor and c2 == 1 or g2 == env.floor and c1 == 1:
                    left_sup = 1
                if g1 == env.floor and c2 == 2 or g2 == env.floor and c1 == 2:
                    right_sup = 1
                if g1 == env.ball or g2 == env.ball:
                    other = g2 if g1 == env.ball else g1
                    oc = int(env.geom_class[other])
                    if oc == 4:
                        pole_hit = 1
                    sign = 1.0 if g2 == env.ball else -1.0
                    if oc in (1, 2):
                        foot_mask |= oc
                        for axis in range(3):
                            shoe[s, oc - 1, axis] += sign * (
                                force[0] * con.frame[axis]
                                + force[1] * con.frame[3 + axis]
                                + force[2] * con.frame[6 + axis]
                            )
                    elif oc == 3:
                        nonfoot_ball = 1
                    elif other == env.floor:
                        floor_z[s] += sign * (
                            force[0] * con.frame[2]
                            + force[1] * con.frame[5]
                            + force[2] * con.frame[8]
                        )

            rzz = float(np.clip(d.xmat[env.pelvis, 8], -1.0, 1.0))
            tilt_deg = math.degrees(math.acos(rzz))
            fall = float(d.qpos[2] < 0.25 or rzz < 0.55 or np.dot(d.qvel[:6], d.qvel[:6]) > 100.)
            down = float(np.maximum(-shoe[s, :, 2], 0.0).sum())
            clamp = min(down, max(0.0, float(floor_z[s]) - self.weight))
            phys[s] = [
                t0, bx, by, bvx, bvy, float(foot_mask), float(nonfoot_ball),
                float(pole_hit), fall, float(left_sup), float(right_sup),
                0.0, 0.0, rx, ry, clamp, tilt_deg,
            ]

        return dict(
            physical=phys,
            shoe_force=shoe,
            floor_vertical=floor_z,
            ball_weight_N=self.weight,
            motor_action=c.copy(),
        )

    def snapshot(self):
        snap = mujoco.MjData(self.env.m)
        mujoco.mj_copyData(snap, self.env.m, self.env.d)
        return snap

    def restore(self, snap):
        mujoco.mj_copyData(self.env.d, self.env.m, snap)

    def state_arrays(self):
        d = self.env.d
        return (
            d.qpos.copy(),
            d.qvel.copy(),
            np.array(
                [d.time, *d.qpos[:2], *d.qpos[self.ballq : self.ballq + 2], *d.qvel[self.ballv : self.ballv + 2]],
                dtype=np.float64,
            ),
        )


@dataclass(frozen=True)
class Observation:
    seconds: float
    body: np.ndarray
    rgb: np.ndarray


@dataclass(frozen=True)
class Pulse:
    """A specified physical impulse in the course XY axes."""

    tick: int
    target: str
    velocity_delta: tuple[float, float]


class Sensors:
    def __init__(self, runner):
        env = runner.env
        self.site = env.m.site("policy_camera").id
        self.renderer = mujoco.Renderer(env.m, height=IMAGE_SIDE, width=IMAGE_SIDE)
        self.history = np.empty((HISTORY, BODY_DIM), dtype=np.float32)
        self.rgb = np.zeros((IMAGE_SIDE, IMAGE_SIDE, 3), dtype=np.uint8)

    def close(self):
        self.renderer.close()

    def camera(self, data):
        self.renderer.update_scene(data)
        scene = self.renderer.scene
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        rotation = data.site_xmat[self.site].reshape(3, 3)
        for eye in scene.camera:
            eye.pos[:] = data.site_xpos[self.site]
            eye.forward[:] = rotation[:, 0]
            eye.up[:] = rotation[:, 2]
            eye.frustum_center = 0.0
            eye.frustum_top = eye.frustum_near * 1.32
            eye.frustum_bottom = -eye.frustum_top
        return self.renderer.render()

    def observe(self, runner, tick, *, blocked_from=None):
        env = runner.env
        data = env.d
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, data.sensor("orientation").data)
        body = np.r_[
            data.qpos[env.qj],
            data.qvel[env.vj],
            -rotation[6:],
            data.sensor("angular-velocity").data,
        ]
        if tick == 0:
            self.history[:] = body
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = body
        if blocked_from is not None and tick >= blocked_from:
            self.rgb = np.zeros_like(self.rgb)
        elif tick % CAMERA_INTERVAL == 0:
            self.rgb = self.camera(data)
        return Observation(tick * DT, self.history.copy(), self.rgb.copy())


def episode(
    runner,
    offset,
    controller,
    *,
    sensors=None,
    pulse=None,
    blocked_from=None,
    steps=STEPS,
    record=False,
    stop_on_fall=True,
    prefix=None,
):
    """Execute the controller from the course reset and keep scoring data out of its API."""
    if prefix is None:
        runner.reset(offset)
    env, data = runner.env, runner.env.d
    qpos, qvel = [data.qpos.copy()], [data.qvel.copy()]
    actions, physical, shoe, floor, bodies, images = [], [], [], [], [], []
    if pulse is not None:
        if pulse.target == "ball":
            body = int(env.m.geom_bodyid[env.ball])
            mass = env.m.body_mass[body]
        elif pulse.target == "pelvis":
            body = env.pelvis
            mass = env.m.body_subtreemass[body]
        else:
            raise ValueError(f"Unknown pulse target {pulse.target}")
        force = mass * np.asarray(pulse.velocity_delta) / DT
    start = 0 if prefix is None else len(prefix["motor_actions"])
    for tick in range(start, steps):
        obs = None if sensors is None else sensors.observe(runner, tick, blocked_from=blocked_from)
        action = np.asarray(controller(tick, obs), dtype=np.float64)
        if pulse is not None and tick == pulse.tick:
            data.xfrc_applied[body, :2] = force
        step = runner.step(action)
        if pulse is not None and tick == pulse.tick:
            data.xfrc_applied[body, :2] = 0.0
        actions.append(action)
        qpos.append(data.qpos.copy())
        qvel.append(data.qvel.copy())
        physical.append(step["physical"])
        shoe.append(step["shoe_force"])
        floor.append(step["floor_vertical"])
        if record:
            bodies.append(obs.body)
            images.append(obs.rgb)
        if stop_on_fall and np.any(step["physical"][:, 8]):
            break
    end = runner.state_arrays()[2]
    trace = dict(
        qpos=np.asarray(qpos),
        qvel=np.asarray(qvel),
        motor_actions=np.asarray(actions),
        physical=np.concatenate(physical),
        shoe_force=np.concatenate(shoe),
        floor_vertical=np.concatenate(floor),
        ball_weight_N=runner.weight,
        end=end,
        offset=np.asarray(offset),
        route_xy=env.original_case.qpos[:, :2],
        poles_xy=env.original_case.poles_xy,
        reference_start_frame=0,
        n_poles=3,
        scene_sha256=env.metadata["scene_sha256"],
    )
    if record:
        trace.update(body=np.asarray(bodies), rgb=np.asarray(images))
    if prefix is not None:
        for key in ("qpos", "qvel"):
            trace[key] = np.concatenate((prefix[key][:-1], trace[key]))
        for key in ("motor_actions", "physical", "shoe_force", "floor_vertical"):
            trace[key] = np.concatenate((prefix[key], trace[key]))
    return trace


def compact_score(trace, *, referee_version=JOINT_FINISH_REFEREE):
    """Lightweight score summary using referee_v2."""
    from referee_v2 import score_v2
    return score_v2(trace)
