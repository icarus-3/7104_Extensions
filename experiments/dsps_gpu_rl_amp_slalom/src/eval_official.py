"""Parallel official CPU MuJoCo 3.17.0 evaluator for Stage 1 Teacher (and Stage 2 Student)."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np
import torch
import mujoco

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
    str(REPO / "experiments/dsps_multistep_tvlqr_dagger/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
]

from recovery_io import make_imu_runner, protocol
from sim import Pulse, episode
from referee_v2 import score_v2_from_trace, GATES, END, END_HALF_WIDTH, CONTROL_RADIUS, TIME_LIMIT, TOL, crossing
from amp_bank import DEFAULT_DOF_POS
from teacher_model import TeacherActorCritic
from course_constants import GATES_XY, GATE_SIGNS, END_XY, BALL_RADIUS, ACTION_SCALE, HISTORY_LEN, PELVIS_MASS, DT_CTRL

C_DEFAULT = (2.0 * DEFAULT_DOF_POS).astype(np.float64)
APEX_XY = np.array([
    [-2.000, 2.418 + 0.48],
    [ 0.024, 2.546 - 0.48],
    [ 1.839, 2.517 + 0.48],
    [ 3.200, 2.500],
], dtype=np.float64)


def _rot2d_inv_np(v, cy, sy):
    return np.array([cy * v[0] + sy * v[1], -sy * v[0] + cy * v[1]], dtype=np.float32)


def _yaw_from_quat_np(q):
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _target_wp_np(bxy, stage):
    s = min(max(int(stage), 0), 3)
    wp = APEX_XY[s].copy()
    if s == 0 and bxy[0] > -2.35 and bxy[1] < 2.65:
        wp[:] = [-2.45, 2.90]
    elif s == 1 and bxy[0] > -0.35 and bxy[1] > 2.30:
        wp[:] = [-0.45, 2.05]
    elif s == 2 and bxy[0] > 1.45 and bxy[1] < 2.75:
        wp[:] = [1.35, 3.00]
    return wp


class TeacherCPUController:
    """Bit-identical phase-free observation extractor + teacher inference on CPU Q1Runner."""

    def __init__(self, model: TeacherActorCritic):
        self.model = model
        self.reset_state()

    def reset_state(self):
        self.ball_stage = 0
        self.robot_stage = 0
        self.acquired = False
        self.prev_rxy = None
        self.prev_bxy = None
        self.prev_act = None
        self.prop_hist = None

    def _update_stages(self, rxy, bxy):
        if self.prev_rxy is not None:
            for i in range(3):
                px, py = GATES_XY[i]
                sign = GATE_SIGNS[i]
                if self.ball_stage == i and self.prev_bxy[0] < px <= bxy[0]:
                    ratio = (px - self.prev_bxy[0]) / max(bxy[0] - self.prev_bxy[0], 1e-6)
                    yc = self.prev_bxy[1] + ratio * (bxy[1] - self.prev_bxy[1])
                    if 0.23 <= sign * (yc - py) <= 0.85:
                        self.ball_stage = i + 1
                if self.robot_stage == i and self.prev_rxy[0] < px <= rxy[0]:
                    ratio = (px - self.prev_rxy[0]) / max(rxy[0] - self.prev_rxy[0], 1e-6)
                    yc = self.prev_rxy[1] + ratio * (rxy[1] - self.prev_rxy[1])
                    if 0.23 <= sign * (yc - py) <= 0.85:
                        self.robot_stage = i + 1
        self.prev_rxy = rxy.copy()
        self.prev_bxy = bxy.copy()

    def act(self, runner, tick: int) -> np.ndarray:
        d = runner.env.d
        qpos = d.qpos
        qvel = d.qvel
        rxy = qpos[0:2]
        bxy = qpos[29:31]
        bz = float(qpos[31])
        bvel = qvel[28:30]
        q_wxyz = qpos[3:7]

        self._update_stages(rxy, bxy)
        gap = float(np.linalg.norm(rxy - bxy))
        if gap <= 0.42:
            self.acquired = True

        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, q_wxyz)
        proj_g = (-rot[6:9]).astype(np.float32)
        ang_vel = (qvel[3:6] * 0.25).astype(np.float32)
        dof_pos = (qpos[7:29] - DEFAULT_DOF_POS).astype(np.float32)
        dof_vel = (qvel[6:28] * 0.1).astype(np.float32)
        prop = np.concatenate([dof_pos, dof_vel, proj_g, ang_vel], axis=0)

        if tick == 0 or self.prop_hist is None:
            self.prop_hist = np.repeat(prop[None, :], HISTORY_LEN, axis=0)
            self.prev_act = np.clip((qpos[7:29] - DEFAULT_DOF_POS) / ACTION_SCALE, -4.0, 4.0).astype(np.float32)
        else:
            self.prop_hist[:-1] = self.prop_hist[1:]
            self.prop_hist[-1] = prop

        yaw = _yaw_from_quat_np(q_wxyz)
        cy, sy = math.cos(yaw), math.sin(yaw)

        ball_rel_loc = _rot2d_inv_np(bxy - rxy, cy, sy)
        ball_dir_loc = ball_rel_loc / max(gap, 1e-4)
        ball_vel_loc = _rot2d_inv_np(bvel, cy, sy)

        wp = _target_wp_np(bxy, self.ball_stage)
        wp_r_loc = _rot2d_inv_np(wp - rxy, cy, sy)
        wp_b_loc = _rot2d_inv_np(wp - bxy, cy, sy)
        wp_b_dir = wp_b_loc / max(float(np.linalg.norm(wp_b_loc)), 1e-4)

        ai = min(self.ball_stage, 2)
        ni = min(self.ball_stage + 1, 2)
        act_pole_loc = _rot2d_inv_np(np.array(GATES_XY[ai]) - rxy, cy, sy)
        nxt_pole_loc = _rot2d_inv_np(np.array(GATES_XY[ni]) - rxy, cy, sy)
        act_side = float(GATE_SIGNS[ai]) if self.ball_stage < 3 else 0.0
        all_poles_loc = np.concatenate([_rot2d_inv_np(np.array(g) - rxy, cy, sy) for g in GATES_XY])
        fin_loc = _rot2d_inv_np(np.array(END_XY) - rxy, cy, sy)
        stage_oh = np.zeros(4, dtype=np.float32)
        stage_oh[min(self.ball_stage, 3)] = 1.0

        task_obs = np.concatenate([
            np.clip(ball_rel_loc / 2.0, -3.0, 3.0),
            ball_dir_loc,
            np.array([min(gap, 5.0), np.clip(bz - BALL_RADIUS, -0.2, 1.0)], dtype=np.float32),
            np.clip(ball_vel_loc, -4.0, 4.0),
            np.clip(wp_r_loc / 2.0, -3.0, 3.0),
            np.clip(wp_b_loc / 2.0, -3.0, 3.0),
            wp_b_dir,
            np.clip(act_pole_loc / 2.0, -3.0, 3.0),
            np.array([act_side], dtype=np.float32),
            np.clip(nxt_pole_loc / 2.0, -3.0, 3.0),
            np.clip(all_poles_loc / 3.0, -3.0, 3.0),
            np.clip(fin_loc / 3.0, -3.0, 3.0),
            stage_oh,
            np.array([1.0 if self.robot_stage >= 3 else 0.0, 1.0 if self.acquired else 0.0], dtype=np.float32),
        ])
        actor_obs = np.concatenate([self.prop_hist.reshape(-1), self.prev_act, task_obs], axis=0)
        with torch.no_grad():
            act = self.model.act_mean(torch.from_numpy(actor_obs).unsqueeze(0)).squeeze(0).numpy()
        act = np.clip(act, -4.0, 4.0).astype(np.float32)
        self.prev_act = act
        return C_DEFAULT + act.astype(np.float64)


def make_generalized_cases(n: int = 64, seed: int = 2026) -> list[dict]:
    """Deterministic generalized random-start + strong 360-deg disturbance suite."""
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n):
        rx = float(rng.uniform(-3.45, -2.65))
        ry = float(rng.uniform(1.95, 3.00))
        yaw = float(rng.uniform(-math.pi, math.pi))
        for _ in range(50):
            r_b = float(rng.uniform(0.24, 0.78))
            ang_b = float(rng.uniform(-math.pi, math.pi))
            bx = float(np.clip(rx + r_b * math.cos(ang_b), -3.75, -2.30))
            by = float(np.clip(ry + r_b * math.sin(ang_b), 1.70, 3.20))
            if math.hypot(bx - rx, by - ry) >= 0.23 and math.hypot(bx - GATES_XY[0][0], by - GATES_XY[0][1]) >= 0.30:
                break
        push_tick = int(rng.integers(70, 360))
        push_ang = float(rng.uniform(-math.pi, math.pi))
        if i % 4 == 3:
            target = "ball"
            dv = float(rng.uniform(0.20, 0.45))
        else:
            target = "pelvis"
            dv = float(rng.uniform(0.08, 0.28))
        cases.append(dict(
            case=f"gen-{seed}-{i:03d}",
            robot_xy=[rx, ry],
            robot_yaw=yaw,
            ball_xy=[bx, by],
            pulse=dict(tick=push_tick, target=target, velocity_delta=[dv * math.cos(push_ang), dv * math.sin(push_ang)]),
            dv_mag=dv,
        ))
    return cases


def score_generalized_trace(trace) -> dict:
    """Exact physical scoring for generalized random-start episodes under post-pole3-finish-v2 rules."""
    p = np.asarray(trace["physical"], dtype=float)
    qpos = np.asarray(trace["qpos"], dtype=float)
    t_phys = p[:, 0]
    t_end = float(t_phys[-1] + 0.002)
    t = np.r_[t_phys, t_end]
    robot = np.vstack([p[:, 13:15], qpos[-1, 0:2]])
    ball = np.vstack([p[:, 1:3], qpos[-1, 29:31]])

    r_end_t, r_end_y = crossing(t, robot, END[0])
    b_end_t, b_end_y = crossing(t, ball, END[0])
    joint = None if (r_end_t is None or b_end_t is None) else max(r_end_t, b_end_t)
    stop = t[-1] if joint is None else min(t[-1], joint)
    ep_idx = int(np.searchsorted(t, stop, side="left"))
    pt = np.r_[t[:ep_idx], stop]
    pr = np.vstack([robot[:ep_idx], [np.interp(stop, t, robot[:, d]) for d in range(2)]])
    pb = np.vstack([ball[:ep_idx], [np.interp(stop, t, ball[:, d]) for d in range(2)]])
    cutoff = int(np.searchsorted(p[:, 0], stop + TOL, side="right"))
    pp = p[:cutoff]

    poles_b, poles_r = [], []
    for i, pole in enumerate(GATES[:3]):
        sign = 1.0 if i % 2 == 0 else -1.0
        _, yb = crossing(pt, pb, pole[0])
        _, yr = crossing(pt, pr, pole[0])
        ok_b = yb is not None and (0.23 - TOL <= sign * (yb - pole[1]) <= 0.85 + TOL)
        ok_r = yr is not None and (0.23 - TOL <= sign * (yr - pole[1]) <= 0.85 + TOL)
        poles_b.append(ok_b)
        poles_r.append(ok_r)

    no_fall = not bool(pp[:, 8].any())
    no_pole = not bool(pp[:, 7].any())
    within_time = joint is not None and joint <= TIME_LIMIT + TOL
    lane_ok = (r_end_y is not None and b_end_y is not None and
               abs(r_end_y - END[1]) <= END_HALF_WIDTH + TOL and
               abs(b_end_y - END[1]) <= END_HALF_WIDTH + TOL)
    passed = bool(all(poles_b) and all(poles_r) and no_fall and no_pole and within_time)
    return dict(
        passed=passed,
        passed_lane=bool(passed and lane_ok),
        poles_ball=sum(poles_b),
        poles_robot=sum(poles_r),
        no_fall=no_fall,
        no_pole=no_pole,
        joint_finish_s=joint,
        steps=len(trace["motor_actions"]),
    )


def run_generalized_episode(runner, case: dict, ctrl: TeacherCPUController, steps: int = 700) -> dict:
    offset = tuple(protocol()["offset_forward_left_m"])
    runner.reset(offset)
    d = runner.env.d
    rx, ry = case["robot_xy"]
    yaw = case["robot_yaw"]
    bx, by = case["ball_xy"]
    d.qpos[0] = rx
    d.qpos[1] = ry
    d.qpos[2] = 0.425
    d.qpos[3] = math.cos(0.5 * yaw)
    d.qpos[4] = 0.0
    d.qpos[5] = 0.0
    d.qpos[6] = math.sin(0.5 * yaw)
    d.qpos[7:29] = DEFAULT_DOF_POS
    d.qpos[29] = bx
    d.qpos[30] = by
    d.qpos[31] = BALL_RADIUS
    d.qpos[32] = 1.0
    d.qpos[33:36] = 0.0
    d.qvel[:] = 0.0
    mujoco.mj_forward(runner.env.m, d)

    pinfo = case["pulse"]
    pulse = Pulse(pinfo["tick"], pinfo["target"], tuple(pinfo["velocity_delta"])) if pinfo else None
    ctrl.reset_state()

    env = runner.env
    if pulse is not None:
        if pulse.target == "ball":
            p_body = int(env.m.geom_bodyid[env.ball])
            p_mass = env.m.body_mass[p_body]
        else:
            p_body = env.pelvis
            p_mass = env.m.body_subtreemass[p_body]
        p_force = p_mass * np.asarray(pulse.velocity_delta) / DT_CTRL

    qpos_l = [d.qpos.copy()]
    actions_l, phys_l = [], []
    for tick in range(steps):
        u = ctrl.act(runner, tick)
        if pulse is not None and tick == pulse.tick:
            d.xfrc_applied[p_body, :2] = p_force
        st = runner.step(u)
        if pulse is not None and tick == pulse.tick:
            d.xfrc_applied[p_body, :2] = 0.0
        actions_l.append(u)
        qpos_l.append(d.qpos.copy())
        phys_l.append(st["physical"])
        if np.any(st["physical"][:, 8]):
            break
    trace = dict(qpos=np.asarray(qpos_l), motor_actions=np.asarray(actions_l), physical=np.concatenate(phys_l))
    res = score_generalized_trace(trace)
    res["case"] = case["case"]
    return res


_W_RUNNER = None
_W_CTRL = None
_W_OFFSET = None


def _eval_gen_job(case):
    return run_generalized_episode(_W_RUNNER, case, _W_CTRL)


def _eval_off_job(cond):
    _W_CTRL.reset_state()
    pulse = None if cond is None else Pulse(int(cond["tick"]), str(cond["target"]), tuple(cond["velocity_delta"]))
    trace = episode(_W_RUNNER, _W_OFFSET, lambda k, obs: _W_CTRL.act(_W_RUNNER, k), pulse=pulse)
    g2 = score_v2_from_trace(trace)
    return dict(
        case="nominal" if cond is None else cond["case"],
        passed_v2=bool(g2["passed_v2"]),
        passed_v2_lane=bool(g2["passed_v2_lane"]),
        passed_v1=bool(g2["passed_v1"]),
        no_fall=bool(g2["first_fall_s"] is None),
        no_pole=bool(g2["first_pole_contact_s"] is None),
        poles_v2=int(g2["poles_v2"]),
        paired=int(g2["paired_crossings"]),
        joint_finish_s=g2["joint_finish_s"],
        failures_v2=g2["failures_v2"],
    )


def evaluate_teacher_checkpoint(ckpt_path: str | Path, workers: int = 16, full_official: bool = False, gen_n: int = 48, gen_seed: int = 2026) -> dict:
    global _W_RUNNER, _W_CTRL, _W_OFFSET
    t0 = time.perf_counter()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = TeacherActorCritic(ckpt["actor_dim"], ckpt["critic_dim"], ckpt["act_dim"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    torch.set_num_threads(1)

    _W_RUNNER = make_imu_runner(REPO / "experiments/dsps_gpu_rl_amp_slalom/plant")
    _W_CTRL = TeacherCPUController(model)
    _W_OFFSET = tuple(protocol()["offset_forward_left_m"])

    reg = json.loads((REPO / "experiments/dsps_multistep_tvlqr_dagger/results/registration_holdout_320.json").read_text())
    gen_cases = make_generalized_cases(gen_n, seed=gen_seed)

    ctx = mp.get_context("fork")
    out = {}
    with ctx.Pool(processes=workers) as pool:
        gen_res = pool.map(_eval_gen_job, gen_cases)
        out["generalized"] = dict(
            n=len(gen_res),
            pass_cnt=sum(r["passed"] for r in gen_res),
            pass_lane_cnt=sum(r["passed_lane"] for r in gen_res),
            no_fall_cnt=sum(r["no_fall"] for r in gen_res),
            no_pole_cnt=sum(r["no_pole"] for r in gen_res),
            mean_poles_ball=float(np.mean([r["poles_ball"] for r in gen_res])),
            mean_finish_s=float(np.mean([r["joint_finish_s"] for r in gen_res if r["joint_finish_s"] is not None])) if any(r["joint_finish_s"] is not None for r in gen_res) else None,
        )

        suites = {"regression": [None, *reg["late"]]}
        if full_official:
            suites["holdout_96"] = reg["holdout_96"]
            suites["historical_holdout_96"] = reg["historical_holdout_96"]
            suites["multi_axis_holdout_96"] = reg["multi_axis_holdout_96"]
            suites["high_impulse_holdout_32"] = reg["high_impulse_holdout_32"]
        else:
            suites["holdout_sample_24"] = reg["holdout_96"][::4]
            suites["multi_axis_sample_24"] = reg["multi_axis_holdout_96"][::4]
            suites["high_imp_sample_16"] = reg["high_impulse_holdout_32"][::2]

        for sname, conds in suites.items():
            rows = pool.map(_eval_off_job, conds)
            fail_hist = {}
            for r in rows:
                for f in r["failures_v2"]:
                    fail_hist[f] = fail_hist.get(f, 0) + 1
            out[sname] = dict(
                n=len(rows),
                pass_v2=sum(r["passed_v2"] for r in rows),
                pass_v2_lane=sum(r["passed_v2_lane"] for r in rows),
                pass_v1=sum(r["passed_v1"] for r in rows),
                no_fall=sum(r["no_fall"] for r in rows),
                paired_3=sum(r["paired"] == 3 for r in rows),
                fail_hist=fail_hist,
            )

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=str)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--gen-n", type=int, default=64)
    ap.add_argument("--gen-seed", type=int, default=2026)
    args = ap.parse_args()
    res = evaluate_teacher_checkpoint(args.ckpt, workers=args.workers, full_official=args.full, gen_n=args.gen_n, gen_seed=args.gen_seed)
    print(json.dumps(res, indent=2), flush=True)
