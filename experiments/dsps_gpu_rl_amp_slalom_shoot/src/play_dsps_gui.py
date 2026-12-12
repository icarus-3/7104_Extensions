"""Interactive MuJoCo GUI viewer for DSPS (Dribble around poles and take a shot) with custom seed."""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
    str(REPO / "experiments/dsps_multistep_tvlqr_dagger/src"),
]

from recovery_io import make_imu_runner, protocol
from sim import Pulse, Sensors
from amp_bank import DEFAULT_DOF_POS
from course_constants import BALL_RADIUS, DT_CTRL
from course_constants import GOAL_HALF_WIDTH, GOAL_X, POST_GOAL_HOLD_TICKS
from eval_official import make_generalized_cases
from eval_shoot_official import score_slalom_shoot_trace
from vision_shoot_student import DeployableVisionShootController, VisualInertialSlalomShootNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="随机开局与扰动的种子")
    ap.add_argument("--idx", type=int, default=0, help="该种子下的第几局 (0, 1, 2, ...)")
    ap.add_argument("--mode", default="gen", choices=["gen", "official"], help="gen=随机开局+扰动, official=官方固定开局")
    ap.add_argument("--speed", type=float, default=1.0, help="播放倍速 (如 0.5 慢放, 1.0 实时)")
    ap.add_argument("--ckpt", default="experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt")
    ap.add_argument("--no-follow", action="store_true", help="关闭视角自动跟随，完全手动拖视角")
    args = ap.parse_args()

    # 1. 加载纯机载视觉学生策略
    ck = torch.load(REPO / args.ckpt, map_location="cpu", weights_only=False)
    net = VisualInertialSlalomShootNet()
    net.load_state_dict(ck["model"])
    net.eval()
    ctrl = DeployableVisionShootController(net, device="cpu")

    # 2. 初始化 MuJoCo 环境与 32x32 机载传感器
    runner = make_imu_runner(REPO / "experiments/dsps_gpu_rl_amp_slalom/plant")
    sensors = Sensors(runner)
    offset = tuple(protocol()["offset_forward_left_m"])
    runner.reset(offset)
    env = runner.env
    d = env.d

    # 3. 按指定 seed 设定开局状态与中途推搡扰动
    pulse = None
    if args.mode == "gen":
        case = make_generalized_cases(max(16, args.idx + 1), seed=args.seed)[args.idx]
        rx, ry = case["robot_xy"]
        yaw = case["robot_yaw"]
        bx, by = case["ball_xy"]
        d.qpos[0], d.qpos[1], d.qpos[2] = rx, ry, 0.425
        d.qpos[3:7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
        d.qpos[7:29] = DEFAULT_DOF_POS
        d.qpos[29], d.qpos[30], d.qpos[31] = bx, by, BALL_RADIUS
        d.qpos[32:36] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[:] = 0.0
        mujoco.mj_forward(env.m, d)
        pinfo = case["pulse"]
        pulse = Pulse(pinfo["tick"], pinfo["target"], tuple(pinfo["velocity_delta"]))
        print(
            f"[GEN] seed={args.seed} idx={args.idx} | "
            f"robot=({rx:.2f},{ry:.2f}) yaw={math.degrees(yaw):+.1f}° | "
            f"ball=({bx:.2f},{by:.2f}) | push={pinfo['target']}@{pinfo['tick']} dv={pinfo['velocity_delta']}",
            flush=True,
        )
    else:
        print("[OFFICIAL] 官方固定开局", flush=True)

    if pulse is not None:
        p_body = int(env.m.geom_bodyid[env.ball]) if pulse.target == "ball" else env.pelvis
        p_mass = env.m.body_mass[p_body] if pulse.target == "ball" else env.m.body_subtreemass[p_body]
        p_force = p_mass * np.asarray(pulse.velocity_delta) / DT_CTRL

    ctrl.reset()
    qpos_l, act_l, phys_l = [d.qpos.copy()], [], []
    goal_tick = None

    # 4. 启动 MuJoCo 交互式 GUI 窗口
    with mujoco.viewer.launch_passive(env.m, d) as viewer:
        viewer.cam.distance = 4.6
        viewer.cam.elevation = -26.0
        viewer.cam.azimuth = 115.0

        for tick in range(1100):
            if not viewer.is_running():
                break
            t_start = time.perf_counter()

            obs = sensors.observe(runner, tick)
            u = ctrl(tick, obs)

            if pulse is not None and tick == pulse.tick:
                d.xfrc_applied[p_body, :2] = p_force
                print(f"  >>> t={tick * DT_CTRL:.2f}s 触发扰动 ({pulse.target})", flush=True)
            st = runner.step(u)
            if pulse is not None and tick == pulse.tick:
                d.xfrc_applied[p_body, :2] = 0.0

            act_l.append(u)
            qpos_l.append(d.qpos.copy())
            phys_l.append(st["physical"])

            if goal_tick is None and d.qpos[29] >= GOAL_X and abs(d.qpos[30]) <= GOAL_HALF_WIDTH:
                goal_tick = tick
                print(f"  >>> t={tick * DT_CTRL:.2f}s 进球！开始 2.50s 站稳计时...", flush=True)

            if not args.no_follow:
                viewer.cam.lookat[:] = [
                    0.65 * float(d.qpos[0]) + 0.35 * float(d.qpos[29]),
                    0.65 * float(d.qpos[1]) + 0.35 * float(d.qpos[30]),
                    0.40,
                ]
            viewer.sync()

            if tick % 50 == 0:
                print(
                    f"  t={tick * DT_CTRL:5.2f}s | robot=({d.qpos[0]:+.2f},{d.qpos[1]:+.2f}) "
                    f"ball=({d.qpos[29]:+.2f},{d.qpos[30]:+.2f})",
                    flush=True,
                )

            if np.any(st["physical"][:, 8]):
                print(f"  >>> t={tick * DT_CTRL:.2f}s 机器人摔倒，提前结束。", flush=True)
                break
            if goal_tick is not None and (tick - goal_tick) >= (POST_GOAL_HOLD_TICKS + 10):
                print(f"  >>> t={tick * DT_CTRL:.2f}s 完成 2.50s 站稳！", flush=True)
                break

            dt_wait = (DT_CTRL / max(args.speed, 1e-3)) - (time.perf_counter() - t_start)
            if dt_wait > 0:
                time.sleep(dt_wait)

        # 播完后保留窗口 2 秒方便观察（也可手动关闭）
        if viewer.is_running():
            time.sleep(2.0)

    sensors.close()
    res = score_slalom_shoot_trace(
        dict(qpos=np.asarray(qpos_l), motor_actions=np.asarray(act_l), physical=np.concatenate(phys_l))
    )
    print("\n=== 官方裁判评分 ===")
    for k, v in res.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
