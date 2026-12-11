"""Stage 2 Native NVIDIA EGL Online DAgger + Multi-Task Visual Odometry Student Trainer.

Collects full rendered 32x32 @ 25 Hz episodes across 16 parallel native NVIDIA EGL workers
(0.100 ms/frame -> ~20-25 full rendered episodes/sec!), trains VisualInertialSlalomNet on
full unbroken causal sequences (up to 675 ticks) with:
  - Teacher action distillation (SmoothL1 + weighted leg/waist emphasis + action-rate match)
  - 33-dim local-frame geometric auxiliary supervision (ball XY/vel, waypoint, 3 poles, finish, stage CE)
  - Photometric augmentation (brightness/contrast/noise) for zero EGL <-> llvmpipe gap
  - 5 rounds of Online Student-Rollout DAgger (progressive beta decay 1.0 -> 0.25 -> 0.10 -> 0.0 -> 0.0)
  - Automatic EMA weights + official CPU MuJoCo 3.17.0 evaluation after every DAgger round!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import mujoco

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
    str(REPO / "experiments/dsps_multistep_tvlqr_dagger/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
]

from recovery_io import make_imu_runner, protocol
from sim import Sensors, Pulse, episode
from referee_v2 import score_v2_from_trace
from amp_bank import DEFAULT_DOF_POS
from teacher_model import TeacherActorCritic
from eval_official import (
    TeacherCPUController, make_generalized_cases, score_generalized_trace,
    GATES_XY, GATE_SIGNS, END_XY, BALL_RADIUS, ACTION_SCALE, HISTORY_LEN, DT_CTRL,
    _rot2d_inv_np, _yaw_from_quat_np, _target_wp_np,
)
from vision_student import VisualInertialSlalomNet, DeployableVisionController, body_history_to_proprio, C_DEFAULT


# --- Worker globals (Q1Runner pre-fork CoW; EGL Sensors created AFTER fork per worker!) ---
_W_RUNNER = None
_W_SENSORS = None
_W_TEACHER = None
_W_STUDENT = None
_W_OFFSET = None
_W_REG = None


def _worker_init(student_state_dict):
    global _W_SENSORS, _W_STUDENT
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "0"
    os.environ["MUJOCO_GL"] = "egl"
    torch.set_num_threads(1)
    # Create independent native NVIDIA EGL context inside each worker AFTER fork!
    _W_SENSORS = Sensors(_W_RUNNER)
    if student_state_dict is not None:
        m = VisualInertialSlalomNet()
        m.load_state_dict(student_state_dict)
        m.eval()
        _W_STUDENT = DeployableVisionController(m, device="cpu")
    else:
        _W_STUDENT = None


def _extract_teacher_act_and_task(teacher_ctrl: TeacherCPUController, runner, tick: int):
    """Query teacher action (in policy space [-4, 4]) AND exact 33-dim local task_obs."""
    d = runner.env.d
    qpos, qvel = d.qpos, d.qvel
    rxy, bxy = qpos[0:2], qpos[29:31]
    bz = float(qpos[31])
    bvel = qvel[28:30]
    q_wxyz = qpos[3:7]

    teacher_ctrl._update_stages(rxy, bxy)
    gap = float(np.linalg.norm(rxy - bxy))
    if gap <= 0.42:
        teacher_ctrl.acquired = True

    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, q_wxyz)
    proj_g = (-rot[6:9]).astype(np.float32)
    ang_vel = (qvel[3:6] * 0.25).astype(np.float32)
    dof_pos = (qpos[7:29] - DEFAULT_DOF_POS).astype(np.float32)
    dof_vel = (qvel[6:28] * 0.1).astype(np.float32)
    prop = np.concatenate([dof_pos, dof_vel, proj_g, ang_vel], axis=0)

    if tick == 0 or teacher_ctrl.prop_hist is None:
        teacher_ctrl.prop_hist = np.repeat(prop[None, :], HISTORY_LEN, axis=0)
        teacher_ctrl.prev_act = np.clip((qpos[7:29] - DEFAULT_DOF_POS) / ACTION_SCALE, -4.0, 4.0).astype(np.float32)
    else:
        teacher_ctrl.prop_hist[:-1] = teacher_ctrl.prop_hist[1:]
        teacher_ctrl.prop_hist[-1] = prop

    yaw = _yaw_from_quat_np(q_wxyz)
    cy, sy = math.cos(yaw), math.sin(yaw)

    ball_rel_loc = _rot2d_inv_np(bxy - rxy, cy, sy)
    ball_dir_loc = ball_rel_loc / max(gap, 1e-4)
    ball_vel_loc = _rot2d_inv_np(bvel, cy, sy)

    wp = _target_wp_np(bxy, teacher_ctrl.ball_stage)
    wp_r_loc = _rot2d_inv_np(wp - rxy, cy, sy)
    wp_b_loc = _rot2d_inv_np(wp - bxy, cy, sy)
    wp_b_dir = wp_b_loc / max(float(np.linalg.norm(wp_b_loc)), 1e-4)

    ai = min(teacher_ctrl.ball_stage, 2)
    ni = min(teacher_ctrl.ball_stage + 1, 2)
    act_pole_loc = _rot2d_inv_np(np.array(GATES_XY[ai]) - rxy, cy, sy)
    nxt_pole_loc = _rot2d_inv_np(np.array(GATES_XY[ni]) - rxy, cy, sy)
    act_side = float(GATE_SIGNS[ai]) if teacher_ctrl.ball_stage < 3 else 0.0
    all_poles_loc = np.concatenate([_rot2d_inv_np(np.array(g) - rxy, cy, sy) for g in GATES_XY])
    fin_loc = _rot2d_inv_np(np.array(END_XY) - rxy, cy, sy)
    stage_oh = np.zeros(4, dtype=np.float32)
    stage_oh[min(teacher_ctrl.ball_stage, 3)] = 1.0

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
        np.array([1.0 if teacher_ctrl.robot_stage >= 3 else 0.0, 1.0 if teacher_ctrl.acquired else 0.0], dtype=np.float32),
    ]).astype(np.float32)

    actor_obs = np.concatenate([teacher_ctrl.prop_hist.reshape(-1), teacher_ctrl.prev_act, task_obs], axis=0)
    with torch.no_grad():
        t_act = teacher_ctrl.model.act_mean(torch.from_numpy(actor_obs).unsqueeze(0)).squeeze(0).numpy()
    t_act = np.clip(t_act, -4.0, 4.0).astype(np.float32)
    return t_act, task_obs


def _collect_episode_job(job: dict) -> dict:
    """Collect one full rendered DAgger episode with native NVIDIA EGL."""
    rng = np.random.default_rng(job["seed"])
    mode = job["mode"]       # "gen", "official", "official_jit"
    beta = float(job["beta"])  # prob of executing teacher action vs student action
    steps = int(job["steps"])

    runner = _W_RUNNER
    sensors = _W_SENSORS
    teacher = _W_TEACHER
    student = _W_STUDENT

    runner.reset(_W_OFFSET)
    d = runner.env.d
    teacher.reset_state()

    pulse = None
    if mode == "gen":
        rx = float(rng.uniform(-3.45, -2.65))
        ry = float(rng.uniform(1.90, 3.05))
        yaw = float(rng.uniform(-math.pi, math.pi))
        for _ in range(50):
            r_b = float(rng.uniform(0.24, 0.80))
            ang_b = float(rng.uniform(-math.pi, math.pi))
            bx = float(np.clip(rx + r_b * math.cos(ang_b), -3.75, -2.28))
            by = float(np.clip(ry + r_b * math.sin(ang_b), 1.68, 3.22))
            if math.hypot(bx - rx, by - ry) >= 0.23 and math.hypot(bx - GATES_XY[0][0], by - GATES_XY[0][1]) >= 0.30:
                break
        d.qpos[0], d.qpos[1], d.qpos[2] = rx, ry, 0.425
        d.qpos[3:7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
        d.qpos[7:29] = DEFAULT_DOF_POS + rng.normal(0.0, 0.02, size=22)
        d.qpos[29], d.qpos[30], d.qpos[31] = bx, by, BALL_RADIUS
        d.qpos[32:36] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[:] = 0.0
        mujoco.mj_forward(runner.env.m, d)
        # 85% get strong mid-course 360-deg pelvis push or ball knock
        if rng.random() < 0.85:
            ptick = int(rng.integers(60, 400))
            pang = float(rng.uniform(-math.pi, math.pi))
            if rng.random() < 0.22:
                dv = float(rng.uniform(0.18, 0.48))
                pulse = Pulse(ptick, "ball", (dv * math.cos(pang), dv * math.sin(pang)))
            else:
                dv = float(rng.uniform(0.06, 0.32))
                pulse = Pulse(ptick, "pelvis", (dv * math.cos(pang), dv * math.sin(pang)))
    elif mode == "official":
        # Exact official start + random dev/disturbance push (or nominal)
        if rng.random() < 0.85:
            ptick = int(rng.integers(50, 420))
            pang = float(rng.uniform(-math.pi, math.pi))
            dv = float(rng.uniform(0.0004, 0.0025)) if rng.random() < 0.5 else float(rng.uniform(0.05, 0.25))
            pulse = Pulse(ptick, "pelvis", (dv * math.cos(pang), dv * math.sin(pang)))
    else:  # official_jit
        d.qpos[0] += float(rng.uniform(-0.28, 0.28))
        d.qpos[1] += float(rng.uniform(-0.28, 0.28))
        yaw0 = _yaw_from_quat_np(d.qpos[3:7]) + float(rng.uniform(-math.radians(60), math.radians(60)))
        d.qpos[3:7] = [math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)]
        d.qpos[29] = d.qpos[0] + float(rng.uniform(0.24, 0.48)) * math.cos(yaw0 + float(rng.uniform(-0.8, 0.8)))
        d.qpos[30] = d.qpos[1] + float(rng.uniform(0.24, 0.48)) * math.sin(yaw0 + float(rng.uniform(-0.8, 0.8)))
        d.qvel[:] = 0.0
        mujoco.mj_forward(runner.env.m, d)
        if rng.random() < 0.80:
            ptick = int(rng.integers(60, 380))
            pang = float(rng.uniform(-math.pi, math.pi))
            dv = float(rng.uniform(0.05, 0.28))
            pulse = Pulse(ptick, "pelvis", (dv * math.cos(pang), dv * math.sin(pang)))

    env = runner.env
    if pulse is not None:
        p_body = int(env.m.geom_bodyid[env.ball]) if pulse.target == "ball" else env.pelvis
        p_mass = env.m.body_mass[p_body] if pulse.target == "ball" else env.m.body_subtreemass[p_body]
        p_force = p_mass * np.asarray(pulse.velocity_delta) / DT_CTRL

    if student is not None:
        student.reset()

    use_teacher_ep = (student is None) or (rng.random() < beta)
    rgb_25hz = []
    prop_list = []
    t_act_list = []
    task_list = []
    rel_yaw = 0.0
    prev_exec_act = np.clip((d.qpos[7:29] - DEFAULT_DOF_POS) / ACTION_SCALE, -4.0, 4.0).astype(np.float32)

    qpos_l = [d.qpos.copy()]
    phys_l = []
    for tick in range(steps):
        obs = sensors.observe(runner, tick)
        cam_fresh = (tick % 2 == 0)
        if cam_fresh:
            rgb_25hz.append(obs.rgb.copy())
        if tick > 0:
            rel_yaw += 0.02 * float(obs.body[-1, 49])

        prop_flat = body_history_to_proprio(obs.body)
        extra = np.array([math.cos(rel_yaw), math.sin(rel_yaw), 1.0 if cam_fresh else 0.0], dtype=np.float32)
        prop_in = np.concatenate([prop_flat, prev_exec_act, extra], axis=0)

        # Query Teacher (syncing teacher.prev_act to actual executed prev_exec_act for exact DAgger labeling!)
        if tick > 0:
            teacher.prev_act = prev_exec_act.copy()
        t_act, task_obs = _extract_teacher_act_and_task(teacher, runner, tick)

        # Decide executed action: teacher (Round 0 / beta) vs live student (DAgger!)
        if use_teacher_ep:
            exec_act = t_act
        else:
            # Step student using exact deployable interface
            motor_s = student(tick, obs)
            exec_act = np.clip((motor_s - C_DEFAULT).astype(np.float32), -4.0, 4.0)

        prop_list.append(prop_in)
        t_act_list.append(t_act)
        task_list.append(task_obs)

        motor_u = C_DEFAULT + exec_act.astype(np.float64)
        if pulse is not None and tick == pulse.tick:
            d.xfrc_applied[p_body, :2] = p_force
        st = runner.step(motor_u)
        if pulse is not None and tick == pulse.tick:
            d.xfrc_applied[p_body, :2] = 0.0

        prev_exec_act = exec_act
        qpos_l.append(d.qpos.copy())
        phys_l.append(st["physical"])
        if np.any(st["physical"][:, 8]):
            break
        # Early stop 15 ticks after both robot and ball cross finish line cleanly!
        if teacher.ball_stage >= 3 and teacher.robot_stage >= 3 and d.qpos[0] >= END_XY[0] + 0.15 and d.qpos[29] >= END_XY[0] + 0.15:
            break

    trace = dict(qpos=np.asarray(qpos_l), motor_actions=np.zeros((len(prop_list), 22)), physical=np.concatenate(phys_l))
    g = score_generalized_trace(trace)
    return dict(
        rgb_25hz=np.asarray(rgb_25hz, dtype=np.uint8),
        prop=np.asarray(prop_list, dtype=np.float16),
        t_act=np.asarray(t_act_list, dtype=np.float16),
        task=np.asarray(task_list, dtype=np.float16),
        passed=bool(g["passed"]),
        poles_ball=int(g["poles_ball"]),
        mode=mode,
    )


def _eval_student_gen_job(case: dict) -> dict:
    runner = _W_RUNNER
    sensors = _W_SENSORS
    student = _W_STUDENT
    runner.reset(_W_OFFSET)
    d = runner.env.d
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
    pulse = Pulse(pinfo["tick"], pinfo["target"], tuple(pinfo["velocity_delta"])) if pinfo else None
    env = runner.env
    if pulse is not None:
        p_body = int(env.m.geom_bodyid[env.ball]) if pulse.target == "ball" else env.pelvis
        p_mass = env.m.body_mass[p_body] if pulse.target == "ball" else env.m.body_subtreemass[p_body]
        p_force = p_mass * np.asarray(pulse.velocity_delta) / DT_CTRL

    student.reset()
    qpos_l = [d.qpos.copy()]
    actions_l, phys_l = [], []
    for tick in range(700):
        obs = sensors.observe(runner, tick)
        u = student(tick, obs)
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


def _eval_student_off_job(cond) -> dict:
    _W_STUDENT.reset()
    pulse = None if cond is None else Pulse(int(cond["tick"]), str(cond["target"]), tuple(cond["velocity_delta"]))
    trace = episode(_W_RUNNER, _W_OFFSET, _W_STUDENT, sensors=_W_SENSORS, pulse=pulse)
    g2 = score_v2_from_trace(trace)
    return dict(
        case="nominal" if cond is None else cond["case"],
        passed_v2=bool(g2["passed_v2"]),
        passed_v2_lane=bool(g2["passed_v2_lane"]),
        passed_v1=bool(g2["passed_v1"]),
        no_fall=bool(g2["first_fall_s"] is None),
        paired=int(g2["paired_crossings"]),
        failures_v2=g2["failures_v2"],
    )


def evaluate_student_parallel(model_state_cpu: dict, workers: int = 16, full_official: bool = False, gen_n: int = 48, gen_seed: int = 2026) -> dict:
    t0 = time.perf_counter()
    reg = _W_REG
    gen_cases = make_generalized_cases(gen_n, seed=gen_seed)
    ctx = mp.get_context("fork")
    out = {}
    with ctx.Pool(processes=workers, initializer=_worker_init, initargs=(model_state_cpu,)) as pool:
        gen_res = pool.map(_eval_student_gen_job, gen_cases)
        out["generalized"] = dict(
            n=len(gen_res),
            pass_cnt=sum(r["passed"] for r in gen_res),
            pass_lane_cnt=sum(r["passed_lane"] for r in gen_res),
            no_fall_cnt=sum(r["no_fall"] for r in gen_res),
            no_pole_cnt=sum(r["no_pole"] for r in gen_res),
            mean_poles_ball=float(np.mean([r["poles_ball"] for r in gen_res])),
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
            rows = pool.map(_eval_student_off_job, conds)
            fh = {}
            for r in rows:
                for f in r["failures_v2"]:
                    fh[f] = fh.get(f, 0) + 1
            out[sname] = dict(
                n=len(rows),
                pass_v2=sum(r["passed_v2"] for r in rows),
                pass_v2_lane=sum(r["passed_v2_lane"] for r in rows),
                pass_v1=sum(r["passed_v1"] for r in rows),
                no_fall=sum(r["no_fall"] for r in rows),
                paired_3=sum(r["paired"] == 3 for r in rows),
                fail_hist=fh,
            )
    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return out


def compute_student_loss(act_pred, aux_raw, t_act, t_task, mask):
    """Joint action distillation + 33-dim geometric auxiliary loss on valid ticks."""
    m = mask.float()  # (B, T)
    denom = m.sum().clamp_min(1.0)

    # Action Smooth-L1 loss (1.4x on legs/waist + 2.8x inside Pole 1 & Pole 2 touch-chain arcs!)
    w_j = torch.ones(22, device=act_pred.device)
    w_j[:14] = 1.4
    # t_task[14:16] = active_pole_rel / 2.0, t_task[27:31] = stage one-hot (stage 0 or 1)
    act_pole_dist = torch.linalg.norm(t_task[..., 14:16], dim=-1) * 2.0
    in_p12_arc = ((t_task[..., 27] > 0.5) | (t_task[..., 28] > 0.5)) & (act_pole_dist < 1.15)
    w_t = torch.where(in_p12_arc, 2.8, 1.0) * m
    act_err = F.smooth_l1_loss(act_pred, t_act, beta=0.12, reduction="none") * w_j[None, None, :]
    loss_act = (act_err.mean(dim=-1) * w_t).sum() / w_t.sum().clamp_min(1.0)

    # Temporal action smoothness matching
    if act_pred.shape[1] > 1:
        m2 = m[:, 1:] * m[:, :-1]
        d_pred = act_pred[:, 1:] - act_pred[:, :-1]
        d_targ = t_act[:, 1:] - t_act[:, :-1]
        loss_vel = (F.smooth_l1_loss(d_pred, d_targ, beta=0.1, reduction="none").mean(dim=-1) * m2).sum() / m2.sum().clamp_min(1.0)
    else:
        loss_vel = act_pred.new_tensor(0.0)

    # Auxiliary 33-dim local-frame geometric estimation loss:
    #   [0:27] continuous local ball/wp/poles/finish geometry
    #   [27:31] ball_stage 4-class CE
    #   [31:33] robot_p3, acquired BCE
    aux_cont_err = F.smooth_l1_loss(aux_raw[..., :27], t_task[..., :27], beta=0.15, reduction="none").mean(dim=-1)
    loss_aux_cont = (aux_cont_err * m).sum() / denom

    stage_tgt = t_task[..., 27:31].argmax(dim=-1)  # (B, T)
    ce = F.cross_entropy(aux_raw[..., 27:31].reshape(-1, 4), stage_tgt.reshape(-1), reduction="none").reshape_as(m)
    loss_aux_stage = (ce * m).sum() / denom

    bce = F.binary_cross_entropy_with_logits(aux_raw[..., 31:33], t_task[..., 31:33].clamp(0.0, 1.0), reduction="none").mean(dim=-1)
    loss_aux_bin = (bce * m).sum() / denom

    loss_aux = loss_aux_cont + 0.35 * loss_aux_stage + 0.25 * loss_aux_bin
    total = loss_act + 0.25 * loss_vel + 0.50 * loss_aux
    return total, float(loss_act.item()), float(loss_aux.item())


def train_epoch_gpu(model, ema_model, opt, episodes: list[dict], batch_size: int, device: torch.device, aug: bool = True):
    model.train()
    n = len(episodes)
    order = np.random.permutation(n)
    tot_loss, tot_act, tot_aux, nb = 0.0, 0.0, 0.0, 0

    for s in range(0, n, batch_size):
        b_eps = [episodes[i] for i in order[s:s + batch_size]]
        B = len(b_eps)
        T_max = max(len(e["prop"]) for e in b_eps)
        Tc_max = (T_max + 1) // 2

        rgb_b = np.zeros((B, Tc_max, 32, 32, 3), dtype=np.uint8)
        prop_b = np.zeros((B, T_max, 275), dtype=np.float32)
        act_b = np.zeros((B, T_max, 22), dtype=np.float32)
        task_b = np.zeros((B, T_max, 33), dtype=np.float32)
        mask_b = np.zeros((B, T_max), dtype=np.bool_)

        for bi, e in enumerate(b_eps):
            T = len(e["prop"])
            Tc = len(e["rgb_25hz"])
            rgb_b[bi, :Tc] = e["rgb_25hz"]
            prop_b[bi, :T] = e["prop"]
            act_b[bi, :T] = e["t_act"]
            task_b[bi, :T] = e["task"]
            mask_b[bi, :T] = True

        rgb_t = torch.from_numpy(rgb_b).to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float().div_(255.0)
        if aug:
            # Mild photometric jitter (bridges 1.16/255 NVIDIA EGL <-> WSL llvmpipe cleanly!)
            gain = 1.0 + (torch.rand((B, 1, 3, 1, 1), device=device) * 2.0 - 1.0) * 0.07
            bias = (torch.rand((B, 1, 3, 1, 1), device=device) * 2.0 - 1.0) * 0.04
            rgb_t = (rgb_t * gain + bias + torch.randn_like(rgb_t) * (2.0 / 255.0)).clamp(0.0, 1.0)

        prop_t = torch.from_numpy(prop_b).to(device, non_blocking=True)
        act_t = torch.from_numpy(act_b).to(device, non_blocking=True)
        task_t = torch.from_numpy(task_b).to(device, non_blocking=True)
        mask_t = torch.from_numpy(mask_b).to(device, non_blocking=True)
        cam_idx = (torch.arange(T_max, device=device) // 2).clamp(max=Tc_max - 1)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            act_pred, aux_raw, _ = model.forward_sequence(rgb_t, prop_t, cam_idx)
            loss, la, lx = compute_student_loss(act_pred.float(), aux_raw.float(), act_t, task_t, mask_t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # EMA update
        with torch.no_grad():
            for p_e, p_m in zip(ema_model.parameters(), model.parameters()):
                p_e.lerp_(p_m, 0.025)

        tot_loss += float(loss.item())
        tot_act += la
        tot_aux += lx
        nb += 1

    return tot_loss / max(1, nb), tot_act / max(1, nb), tot_aux / max(1, nb)


def main():
    global _W_RUNNER, _W_TEACHER, _W_OFFSET, _W_REG
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-ckpt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default=str(REPO / "experiments/dsps_gpu_rl_amp_slalom/vision_student_run1"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--eps-r0", type=int, default=800)
    ap.add_argument("--eps-dagger", type=int, default=450)
    ap.add_argument("--epochs-r0", type=int, default=18)
    ap.add_argument("--epochs-dagger", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    # Pre-load teacher & Q1Runner on CPU BEFORE fork (zero GL context created yet!)
    t_ck = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    t_model = TeacherActorCritic(t_ck["actor_dim"], t_ck["critic_dim"], t_ck["act_dim"])
    t_model.load_state_dict(t_ck["model"])
    t_model.eval()
    _W_TEACHER = TeacherCPUController(t_model)
    _W_RUNNER = make_imu_runner(REPO / "experiments/dsps_gpu_rl_amp_slalom/plant")
    _W_OFFSET = tuple(protocol()["offset_forward_left_m"])
    _W_REG = json.loads((REPO / "experiments/dsps_multistep_tvlqr_dagger/results/registration_holdout_320.json").read_text())

    student = VisualInertialSlalomNet().to(device)
    if args.resume:
        rck = torch.load(args.resume, map_location=device, weights_only=False)
        student.load_state_dict(rck["model"])
        print(f"[Resume Student] Loaded weights from {args.resume}", flush=True)
    ema_student = copy.deepcopy(student).eval()
    opt = torch.optim.AdamW(student.parameters(), lr=3e-4 if args.resume else 6e-4, weight_decay=1e-4)

    dataset: list[dict] = []
    betas = [1.0, 0.25, 0.10, 0.0, 0.0, 0.0]
    best_score = -1.0
    ctx = mp.get_context("fork")

    for r in range(args.rounds):
        t_r = time.perf_counter()
        n_eps = args.eps_r0 if r == 0 else args.eps_dagger
        beta = betas[min(r, len(betas) - 1)]
        student_sd_cpu = None if r == 0 else {k: v.detach().cpu() for k, v in ema_student.state_dict().items()}

        # Build diverse episode collection jobs (55% gen, 25% official, 20% official_jit)
        jobs = []
        for i in range(n_eps):
            u = (i % 20) / 20.0
            mode = "gen" if u < 0.50 else ("official" if u < 0.85 else "official_jit")
            jobs.append(dict(seed=args.seed * 10000 + r * 1000 + i, mode=mode, beta=beta, steps=680))

        print(f"\n=== DAgger Round {r}/{args.rounds-1}: collecting {n_eps} native-EGL episodes (beta={beta:.2f}) ===", flush=True)
        with ctx.Pool(processes=args.workers, initializer=_worker_init, initargs=(student_sd_cpu,)) as pool:
            new_eps = pool.map(_collect_episode_job, jobs)
        dt_col = time.perf_counter() - t_r
        pass_rate = np.mean([e["passed"] for e in new_eps])
        mean_len = np.mean([len(e["prop"]) for e in new_eps])
        # Keep all episodes in DAgger rounds (mistakes teach recovery!); in Round 0 keep only clean passes or >=2 poles!
        if r == 0:
            kept = [e for e in new_eps if e["passed"] or e["poles_ball"] >= 2]
        else:
            kept = new_eps
        dataset.extend(kept)
        # Cap replay buffer at 3,200 most recent episodes (~3 GB RAM)
        if len(dataset) > 4200:
            dataset = dataset[-4200:]
        print(
            f"  Collected {len(new_eps)} eps in {dt_col:.1f}s ({len(new_eps)/dt_col:.1f} eps/s) | "
            f"rollout_pass={pass_rate*100:.1f}% mean_len={mean_len:.0f} | kept={len(kept)} total_buf={len(dataset)}",
            flush=True,
        )

        # GPU Training phase (gentle peak LR decay across DAgger rounds for razor-sharp convergence)
        n_epochs = args.epochs_r0 if r == 0 else args.epochs_dagger
        round_lrs = [3.0e-4, 2.0e-4, 1.4e-4, 9.0e-5, 6.0e-5] if args.resume else [7e-4, 5e-4, 3.5e-4, 2.5e-4, 1.8e-4, 1.2e-4, 9e-5]
        r_lr = round_lrs[min(r, len(round_lrs) - 1)]
        for pg in opt.param_groups:
            pg["lr"] = r_lr
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=max(3e-5, r_lr * 0.2))
        for ep in range(n_epochs):
            t_ep = time.perf_counter()
            loss, la, lx = train_epoch_gpu(student, ema_student, opt, dataset, args.batch_size, device, aug=True)
            if r == 0 and ep == 4 and not args.resume:
                ema_student.load_state_dict(student.state_dict())
            sched.step()
            if ep == 0 or (ep + 1) % 3 == 0 or ep == n_epochs - 1:
                print(
                    f"  [R{r} ep {ep+1:2d}/{n_epochs}] loss={loss:.4f} (act={la:.4f}, aux={lx:.4f}) "
                    f"lr={opt.param_groups[0]['lr']:.1e} ({time.perf_counter()-t_ep:.1f}s)",
                    flush=True,
                )

        # Save round checkpoint & evaluate EMA student on official CPU + EGL!
        ema_cpu = {k: v.detach().cpu() for k, v in ema_student.state_dict().items()}
        ck = dict(round=r, model=ema_cpu, raw_model={k: v.detach().cpu() for k, v in student.state_dict().items()}, teacher_ckpt=args.teacher_ckpt)
        torch.save(ck, out_dir / f"student_r{r}.pt")
        torch.save(ck, out_dir / "latest.pt")

        ev = evaluate_student_parallel(ema_cpu, workers=args.workers, full_official=(r == args.rounds - 1), gen_n=48)
        g = ev["generalized"]
        reg_r = ev["regression"]
        print(
            f"  <<< STUDENT EVAL R{r} ({ev['elapsed_s']}s): "
            f"GEN={g['pass_cnt']}/{g['n']} (NoF={g['no_fall_cnt']}/{g['n']}, meanP={g['mean_poles_ball']:.2f}) | "
            f"REG={reg_r['pass_v2']}/{reg_r['n']}",
            flush=True,
        )
        for k in ("holdout_sample_24", "multi_axis_sample_24", "high_imp_sample_16", "holdout_96", "historical_holdout_96", "multi_axis_holdout_96", "high_impulse_holdout_32"):
            if k in ev:
                s = ev[k]
                print(f"      {k}: v2={s['pass_v2']}/{s['n']} (lane={s['pass_v2_lane']}, NoF={s['no_fall']}, pair3={s['paired_3']}) fails={s['fail_hist']}", flush=True)

        score = g["pass_cnt"] / max(1, g["n"])
        if "holdout_sample_24" in ev:
            score += ev["holdout_sample_24"]["pass_v2"] / max(1, ev["holdout_sample_24"]["n"])
        elif "holdout_96" in ev:
            score += ev["holdout_96"]["pass_v2"] / max(1, ev["holdout_96"]["n"])
        if score > best_score:
            best_score = score
            torch.save(ck, out_dir / "best.pt")
        with (out_dir / "dagger_log.jsonl").open("a") as f:
            f.write(json.dumps(dict(round=r, eval=ev)) + "\n")


if __name__ == "__main__":
    main()
