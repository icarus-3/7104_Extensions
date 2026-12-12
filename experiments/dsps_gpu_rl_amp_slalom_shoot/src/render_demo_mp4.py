"""Render high-res broadcast camera + 32x32 onboard POV PiP demo video for Slalom-to-Goal Vision Student."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
import numpy as np
import torch
import mujoco
from PIL import Image, ImageDraw
import imageio.v2 as imageio

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
    str(REPO / "experiments/dsps_multistep_tvlqr_dagger/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
]

from recovery_io import make_imu_runner, protocol
from sim import Sensors, Pulse
from amp_bank import DEFAULT_DOF_POS
from course_constants import BALL_RADIUS, DT_CTRL
from course_constants import GOAL_X, GOAL_HALF_WIDTH, POST_GOAL_HOLD_TICKS
from eval_official import make_generalized_cases
from eval_shoot_official import score_slalom_shoot_trace
from vision_shoot_student import VisualInertialSlalomShootNet, DeployableVisionShootController


def render_episode_video(ckpt_path: str, out_path: str, mode: str = "official", gen_idx: int = 0, gen_seed: int = 9999):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = VisualInertialSlalomShootNet()
    m.load_state_dict(ck["model"])
    m.eval()
    ctrl = DeployableVisionShootController(m, device="cpu")

    runner = make_imu_runner(REPO / "experiments/dsps_gpu_rl_amp_slalom/plant")
    sensors = Sensors(runner)
    ext_renderer = mujoco.Renderer(runner.env.m, height=480, width=640)
    offset = tuple(protocol()["offset_forward_left_m"])

    runner.reset(offset)
    d = runner.env.d
    pulse = None
    title = "Official Start -> 3-Pole Slalom -> Goal Shot -> 2.5s Stand"
    if mode == "gen":
        case = make_generalized_cases(max(16, gen_idx + 1), seed=gen_seed)[gen_idx]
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
        pulse = Pulse(pinfo["tick"], pinfo["target"], tuple(pinfo["velocity_delta"]))
        title = f"Random Start (yaw={math.degrees(yaw):+.0f}d, push={pinfo['target']}@{pinfo['tick']})"

    env = runner.env
    if pulse is not None:
        p_body = int(env.m.geom_bodyid[env.ball]) if pulse.target == "ball" else env.pelvis
        p_mass = env.m.body_mass[p_body] if pulse.target == "ball" else env.m.body_subtreemass[p_body]
        p_force = p_mass * np.asarray(pulse.velocity_delta) / DT_CTRL

    ctrl.reset()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 4.6
    cam.elevation = -26.0
    cam.azimuth = 115.0

    frames = []
    qpos_l, act_l, phys_l = [d.qpos.copy()], [], []
    goal_tick = None
    for tick in range(1100):
        obs = sensors.observe(runner, tick)
        u = ctrl(tick, obs)
        if pulse is not None and tick == pulse.tick:
            d.xfrc_applied[p_body, :2] = p_force
        st = runner.step(u)
        if pulse is not None and tick == pulse.tick:
            d.xfrc_applied[p_body, :2] = 0.0
        act_l.append(u); qpos_l.append(d.qpos.copy()); phys_l.append(st["physical"])

        if goal_tick is None and d.qpos[29] >= GOAL_X and abs(d.qpos[30]) <= GOAL_HALF_WIDTH:
            goal_tick = tick

        # Render at 25 FPS (every 2 ticks)
        if tick % 2 == 0:
            # Smooth tracking camera centered between robot and ball (shifts to goal when ball nears net)
            mx = 0.65 * float(d.qpos[0]) + 0.35 * float(d.qpos[29])
            my = 0.65 * float(d.qpos[1]) + 0.35 * float(d.qpos[30])
            cam.lookat[:] = [mx, my, 0.40]
            ext_renderer.update_scene(d, camera=cam)
            img = ext_renderer.render().copy()

            # Paste 128x128 upscaled 32x32 onboard POV in top-right corner with white border!
            pil = Image.fromarray(img)
            pov = Image.fromarray(obs.rgb).resize((128, 128), Image.NEAREST)
            draw = ImageDraw.Draw(pil)
            draw.rectangle([640 - 138, 10, 640 - 6, 142], fill=(255, 255, 255))
            pil.paste(pov, (640 - 136, 12))

            # Clean HUD bar
            b_spd = float(np.linalg.norm(d.qvel[28:30]))
            r_spd = float(np.linalg.norm(d.qvel[0:2]))
            status = "SLALOM -> GOAL" if goal_tick is None else f"GOAL! STAND HOLD {(tick - goal_tick)*0.02:.2f}s / 2.50s"
            banner_col = (20, 140, 60) if goal_tick is not None else (25, 40, 70)
            draw.rectangle([8, 8, 490, 56], fill=banner_col)
            draw.text((16, 14), f"{title}", fill=(255, 255, 255))
            draw.text((16, 34), f"t={tick*0.02:5.2f}s | {status} | v_ball={b_spd:.2f} v_rob={r_spd:.2f} m/s", fill=(230, 255, 230))
            draw.text((640 - 134, 146), "Onboard 32x32 POV", fill=(255, 255, 255))
            frames.append(np.asarray(pil))

        if np.any(st["physical"][:, 8]):
            break
        if goal_tick is not None and (tick - goal_tick) >= (POST_GOAL_HOLD_TICKS + 10):
            break

    sensors.close()
    ext_renderer.close()
    res = score_slalom_shoot_trace(dict(qpos=np.asarray(qpos_l), motor_actions=np.asarray(act_l), physical=np.concatenate(phys_l)))
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_p), frames, fps=25)
    print(f"Saved {out_p} ({len(frames)} frames, {out_p.stat().st_size/1e6:.2f} MB) | score={res}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="official", choices=["official", "gen"])
    ap.add_argument("--gen-idx", type=int, default=0)
    ap.add_argument("--gen-seed", type=int, default=9999)
    args = ap.parse_args()
    render_episode_video(args.ckpt, args.out, args.mode, args.gen_idx, args.gen_seed)
