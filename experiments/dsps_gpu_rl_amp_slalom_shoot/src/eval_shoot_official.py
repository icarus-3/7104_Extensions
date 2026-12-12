"""Official CPU MuJoCo 3.17.0 evaluator for 5-Stage Slalom -> Cut-In -> Goal Shot -> 2.5s Balance Hold."""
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
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
    str(REPO / "experiments/dsps_multistep_tvlqr_dagger/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
]

from recovery_io import make_imu_runner, protocol
from sim import Pulse
from referee_v2 import GATES, END, TOL, crossing, touches, gate_result
from amp_bank import DEFAULT_DOF_POS
from teacher_model import TeacherActorCritic
from eval_official import make_generalized_cases, _rot2d_inv_np, _yaw_from_quat_np
from course_constants import GATES_XY, GATE_SIGNS, END_XY, BALL_RADIUS, ACTION_SCALE, HISTORY_LEN, DT_CTRL
from course_constants import GOAL_X, GOAL_HALF_WIDTH, GOAL_CENTER_XY, GOAL_TARGET_XY, GOAL_MAX_Z, POST_GOAL_HOLD_TICKS

C_DEFAULT = (2.0 * DEFAULT_DOF_POS).astype(np.float64)
CUTIN_XY = np.array([4.95, 0.55], dtype=np.float64)
APEX_XY = np.array([
    [-2.000, 2.418 + 0.48],
    [ 0.024, 2.546 - 0.48],
    [ 1.839, 2.517 + 0.48],
    [ 7.320, 0.000],
    [ 7.320, 0.000],
], dtype=np.float64)


def _target_wp_shoot_np(bxy, stage):
    s = min(max(int(stage), 0), 4)
    wp = APEX_XY[s].copy()
    if s == 0 and bxy[0] > -2.35 and bxy[1] < 2.65:
        wp[:] = [-2.45, 2.90]
    elif s == 1 and bxy[0] > -0.35 and bxy[1] > 2.30:
        wp[:] = [-0.45, 2.05]
    elif s == 2 and bxy[0] > 1.45 and bxy[1] < 2.75:
        wp[:] = [1.35, 3.00]
    elif s == 3 and (bxy[0] < 3.55 or bxy[1] > 1.85):
        wp[:] = CUTIN_XY
    return wp


class ShootTeacherCPUController:
    """Bit-identical 310-dim observation extractor for Stage 1 Slalom-Shoot Teacher."""

    def __init__(self, model: TeacherActorCritic):
        self.model = model
        self.reset_state()

    def reset_state(self):
        self.ball_stage = 0
        self.robot_stage = 0
        self.goal_scored = False
        self.acquired = False
        self.prev_rxy = None
        self.prev_bxy = None
        self.prev_act = None
        self.prop_hist = None

    def _update_stages(self, rxy, bxy, bz):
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
            if (not self.goal_scored) and self.ball_stage == 3 and self.prev_bxy[0] < GOAL_X <= bxy[0]:
                ratio = (GOAL_X - self.prev_bxy[0]) / max(bxy[0] - self.prev_bxy[0], 1e-6)
                yg = self.prev_bxy[1] + ratio * (bxy[1] - self.prev_bxy[1])
                if abs(yg) <= GOAL_HALF_WIDTH and bz <= GOAL_MAX_Z and self.robot_stage >= 3:
                    self.goal_scored = True
                    self.ball_stage = 4
        self.prev_rxy = rxy.copy()
        self.prev_bxy = bxy.copy()

    def extract_task_and_act(self, runner, tick: int):
        d = runner.env.d
        qpos, qvel = d.qpos, d.qvel
        rxy, bxy = qpos[0:2], qpos[29:31]
        bz = float(qpos[31])
        bvel = qvel[28:30]
        q_wxyz = qpos[3:7]

        self._update_stages(rxy, bxy, bz)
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

        wp = _target_wp_shoot_np(bxy, self.ball_stage)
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
        stage4_oh = np.zeros(4, dtype=np.float32)
        stage4_oh[min(self.ball_stage, 3)] = 1.0

        goal_r_loc = _rot2d_inv_np(np.array(GOAL_CENTER_XY) - rxy, cy, sy)
        goal_b_loc = _rot2d_inv_np(np.array(GOAL_CENTER_XY) - bxy, cy, sy)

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
            stage4_oh,
            np.array([1.0 if self.robot_stage >= 3 else 0.0, 1.0 if self.acquired else 0.0], dtype=np.float32),
            np.clip(goal_r_loc / 4.0, -3.0, 3.0),
            np.clip(goal_b_loc / 4.0, -3.0, 3.0),
            np.array([1.0 if self.goal_scored else 0.0], dtype=np.float32),
        ]).astype(np.float32)  # 38 dims

        actor_obs = np.concatenate([self.prop_hist.reshape(-1), self.prev_act, task_obs], axis=0)
        with torch.no_grad():
            act = self.model.act_mean(torch.from_numpy(actor_obs).unsqueeze(0)).squeeze(0).numpy()
        act = np.clip(act, -4.0, 4.0).astype(np.float32)
        return act, task_obs

    def act(self, runner, tick: int) -> np.ndarray:
        a, _ = self.extract_task_and_act(runner, tick)
        self.prev_act = a
        return C_DEFAULT + a.astype(np.float64)


def score_slalom_shoot_trace(trace, hold_s: float = 2.50) -> dict:
    """Strict physical grading of Slalom (3 poles) -> Goal Scored -> Post-Goal Stand Hold (no fall!)."""
    p = np.asarray(trace["physical"], dtype=float)
    qpos = np.asarray(trace["qpos"], dtype=float)
    t_phys = p[:, 0]
    t = np.r_[t_phys, float(t_phys[-1] + 0.002)]
    robot = np.vstack([p[:, 13:15], qpos[-1, 0:2]])
    ball = np.vstack([p[:, 1:3], qpos[-1, 29:31]])
    bvel = p[:, 3:5]

    # 1. Check 3 poles
    poles_b, poles_r = [], []
    p3_b_t = None
    for i, pole in enumerate(GATES[:3]):
        sign = 1.0 if i % 2 == 0 else -1.0
        tb, yb = crossing(t, ball, pole[0])
        tr, yr = crossing(t, robot, pole[0])
        ok_b = yb is not None and (0.23 - TOL <= sign * (yb - pole[1]) <= 0.85 + TOL)
        ok_r = yr is not None and (0.23 - TOL <= sign * (yr - pole[1]) <= 0.85 + TOL)
        poles_b.append(ok_b)
        poles_r.append(ok_r)
        if i == 2 and ok_b:
            p3_b_t = tb

    # 2. Check goal line crossing (x >= 7.05, |y| <= 1.28)
    g_t, g_y = crossing(t, ball, GOAL_X)
    goal_in_mouth = (g_t is not None) and (abs(g_y) <= GOAL_HALF_WIDTH + TOL)
    shot_speed = None
    if goal_in_mouth:
        gi = min(len(bvel) - 1, int(np.searchsorted(t_phys, g_t)))
        shot_speed = float(np.linalg.norm(bvel[max(0, gi - 5):gi + 1], axis=1).max())

    # 3. Check zero fall, zero pole hit, and 2.50 s hold with 0.05 s tolerance.
    stop_t = t[-1] if not goal_in_mouth else min(t[-1], g_t + hold_s)
    cutoff = int(np.searchsorted(t_phys, stop_t + TOL, side="right"))
    pp = p[:cutoff]
    no_fall = not bool(pp[:, 8].any())
    no_pole = not bool(pp[:, 7].any())

    held_duration = 0.0 if not goal_in_mouth else max(0.0, float(t[-1] - g_t))
    stand_ok = bool(goal_in_mouth and no_fall and held_duration >= hold_s - 0.05)

    # Check final robot x (x < 6.85)
    end_r_x = float(robot[min(len(robot) - 1, cutoff), 0])
    robot_outside_net = end_r_x < 6.85

    # Pre-P3 possession & P1/P2 chains diagnostic
    evs = touches(pp, 0.002)
    g0 = gate_result(t[:cutoff+1], robot[:cutoff+1], ball[:cutoff+1], GATES[0], 1, evs)
    g1 = gate_result(t[:cutoff+1], robot[:cutoff+1], ball[:cutoff+1], GATES[1], -1, evs)
    chains_ok = bool(g0["passed"] and g1["passed"])

    slalom_ok = bool(all(poles_b) and all(poles_r) and no_pole)
    full_pass = bool(slalom_ok and goal_in_mouth and stand_ok and robot_outside_net)
    return dict(
        full_pass=full_pass,
        slalom_ok=slalom_ok,
        chains_p12_ok=chains_ok,
        goal_scored=bool(goal_in_mouth),
        stand_ok=stand_ok,
        no_fall=no_fall,
        no_pole=no_pole,
        robot_outside_net=robot_outside_net,
        poles_ball=sum(poles_b),
        goal_time_s=None if g_t is None else round(float(g_t), 3),
        goal_y_m=None if g_y is None else round(float(g_y), 3),
        shot_speed_mps=None if shot_speed is None else round(shot_speed, 2),
        held_s=round(held_duration, 2),
        end_robot_x=round(end_r_x, 2),
        steps=len(trace["motor_actions"]),
    )


def run_shoot_episode(runner, ctrl, *, case=None, official_cond=None, sensors=None, steps=1100):
    offset = tuple(protocol()["offset_forward_left_m"])
    runner.reset(offset)
    d = runner.env.d

    pulse = None
    if case is not None:
        rx, ry = case["robot_xy"]
        yaw = case["robot_yaw"]
        bx, by = case["ball_xy"]
        d.qpos[0], d.qpos[1], d.qpos[2] = rx, ry, 0.425
        d.qpos[3:7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
        d.qpos[7:29] = DEFAULT_DOF_POS
        d.qpos[29], d.qpos[30], d.qpos[31] = bx, by, BALL_RADIUS
        d.qpos[32:36] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[:] = 0.0
        mujoco.mj_forward(runner.env.m, d)
        pinfo = case["pulse"]
        if pinfo:
            pulse = Pulse(pinfo["tick"], pinfo["target"], tuple(pinfo["velocity_delta"]))
    elif official_cond is not None:
        pulse = Pulse(int(official_cond["tick"]), str(official_cond["target"]), tuple(official_cond["velocity_delta"]))

    env = runner.env
    if pulse is not None:
        p_body = int(env.m.geom_bodyid[env.ball]) if pulse.target == "ball" else env.pelvis
        p_mass = env.m.body_mass[p_body] if pulse.target == "ball" else env.m.body_subtreemass[p_body]
        p_force = p_mass * np.asarray(pulse.velocity_delta) / DT_CTRL

    if hasattr(ctrl, "reset_state"):
        ctrl.reset_state()
    elif hasattr(ctrl, "reset"):
        ctrl.reset()

    qpos_l = [d.qpos.copy()]
    actions_l, phys_l = [], []
    goal_tick = None
    for tick in range(steps):
        obs = None if sensors is None else sensors.observe(runner, tick)
        u = ctrl.act(runner, tick) if sensors is None else ctrl(tick, obs)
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
        if goal_tick is None and d.qpos[29] >= GOAL_X and abs(d.qpos[30]) <= GOAL_HALF_WIDTH:
            goal_tick = tick
        if goal_tick is not None and (tick - goal_tick) >= (POST_GOAL_HOLD_TICKS + 10):
            break

    trace = dict(qpos=np.asarray(qpos_l), motor_actions=np.asarray(actions_l), physical=np.concatenate(phys_l))
    return score_slalom_shoot_trace(trace)


_W_RUNNER = None
_W_CTRL = None


def _eval_gen(case):
    return run_shoot_episode(_W_RUNNER, _W_CTRL, case=case)


def _eval_off(cond):
    return run_shoot_episode(_W_RUNNER, _W_CTRL, official_cond=cond)


def evaluate_shoot_teacher(ckpt_path: str | Path, workers: int = 18, gen_n: int = 48, gen_seed: int = 2026, full: bool = False, episodes=None, development=False):
    global _W_RUNNER, _W_CTRL
    t0 = time.perf_counter()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = TeacherActorCritic(ck["actor_dim"], ck["critic_dim"], ck["act_dim"])
    m.load_state_dict(ck["model"])
    m.eval()
    torch.set_num_threads(1)

    _W_RUNNER = make_imu_runner(REPO / "experiments/dsps_gpu_rl_amp_slalom/plant")
    _W_CTRL = ShootTeacherCPUController(m)
    reg = json.loads((REPO / "experiments/dsps_multistep_tvlqr_dagger/results/registration_holdout_320.json").read_text())

    def summarize(rows):
        g_t = [r["goal_time_s"] for r in rows if r["goal_time_s"] is not None and r["goal_scored"]]
        s_v = [r["shot_speed_mps"] for r in rows if r["shot_speed_mps"] is not None]
        return dict(
            n=len(rows),
            full_pass=sum(r["full_pass"] for r in rows),
            slalom_ok=sum(r["slalom_ok"] for r in rows),
            chains_p12_ok=sum(r["chains_p12_ok"] for r in rows),
            goal_scored=sum(r["goal_scored"] for r in rows),
            stand_ok=sum(r["stand_ok"] for r in rows),
            no_fall=sum(r["no_fall"] for r in rows),
            mean_goal_s=None if not g_t else round(float(np.mean(g_t)), 2),
            mean_shot_mps=None if not s_v else round(float(np.mean(s_v)), 2),
        )

    out = {}
    pool_cases = reg["development_all"] if development else reg["holdout_96"]
    suites = [
        ("gen_shoot", _eval_gen, make_generalized_cases(gen_n, seed=gen_seed)),
        ("development" if development else "official_shoot", _eval_off,
         [None, *reg["late"], *(pool_cases if full else pool_cases[::4])]),
    ]
    with mp.get_context("fork").Pool(workers) as pool:
        for suite, func, conditions in suites:
            rows = pool.map(func, conditions)
            out[suite] = summarize(rows)
            if episodes:
                for i, (case, row) in enumerate(zip(conditions, rows)):
                    print(json.dumps(dict(suite=suite, index=i, condition=case, result=row),
                                     default=lambda x: x.item()), file=episodes)
    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=str)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--gen-n", type=int, default=48)
    ap.add_argument("--gen-seed", type=int, default=2026)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--episodes", type=argparse.FileType("w"))
    ap.add_argument("--output", type=Path)
    ap.add_argument("--development", action="store_true", help="Use development cases for training diagnostics")
    args = ap.parse_args()
    result = evaluate_shoot_teacher(args.ckpt, args.workers, args.gen_n, args.gen_seed,
                                    args.full, args.episodes, args.development)
    data = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(data + "\n")
    print(data, flush=True)
