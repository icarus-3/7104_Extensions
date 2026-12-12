"""Replay the scored waypoint episode in MuJoCo or export an annotated video."""

import argparse
import json
import math
from pathlib import Path
from threading import Event
import time

import mujoco
import numpy as np

from q1_task.kick_envelope import KickEnvelope
from q1_task.shot_audit import confirmed_kick
from .run_receive_at_point import DEFAULT_DDPG, RECEIVE_CHECKPOINT, ROOT, load_models, run, sha256, write_json

WAYPOINT = np.array([4.6, 0.])
DEFAULT_ENVELOPE = (ROOT.parent / 'q1_soccer_official_linux' / 'reports' / 'expert-kick-envelope.json')
LABELS = {
    'RUN': ('跑向接球点', 'Run to waypoint'),
    'RECEIVE': ('接慢速来球', 'Receive pass'),
    'ALIGN': ('绕行对位', 'Align for shot'),
    'INTERCEPT': ('拦截来球', 'Intercept'),
    'SHOOT': ('射门', 'Shoot'),
    'POST_KICK_RECOVER': ('射后减速', 'Brake after kick'),
    'STAND': ('站稳', 'Stand'),
    'goal': ('进球', 'Goal'),
}


def configure_camera(camera):
    camera.lookat[:] = [5.20, 0., .25]
    camera.distance = 5.4
    camera.azimuth = 103.
    camera.elevation = -31.


def mark_waypoint(scene):
    if scene.ngeom >= scene.maxgeom:
        raise RuntimeError('No room for waypoint marker')
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER,
        np.array([.16, .002, 0.]), np.r_[WAYPOINT, .005],
        np.eye(3).ravel(), np.array([.04, .82, .88, .78], dtype=np.float32),
    )
    scene.ngeom += 1


def replay_video(env, rollout, seed, output, provenance):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    output.mkdir(parents=True, exist_ok=False)
    fps, width, height = 25, 1280, 720
    p = env.player
    p.model.vis.global_.offwidth = max(p.model.vis.global_.offwidth, width)
    p.model.vis.global_.offheight = max(p.model.vis.global_.offheight, height)
    camera = mujoco.MjvCamera()
    configure_camera(camera)
    font_path = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    has_chinese = font_path.exists()
    font = ImageFont.truetype(str(font_path), 26) if has_chinese else ImageFont.load_default(size=24)
    caption = ImageFont.truetype(str(font_path), 16) if has_chinese else ImageFont.load_default(size=16)
    frames = 0
    shoot_at = None
    release_speed = None
    temporary = output / 'replay.partial.mp4'

    with mujoco.Renderer(p.model, height=height, width=width) as renderer, imageio.get_writer(
        str(temporary), fps=fps, codec='libx264', pixelformat='yuv420p',
        macro_block_size=2, ffmpeg_log_level='error', output_params=['-movflags', '+faststart'],
    ) as writer:
        def frame(_, phase, cause):
            nonlocal frames, shoot_at, release_speed
            now = float(p.data.time)
            if phase == 'SHOOT' and shoot_at is None:
                # Frame callbacks run after each 20 ms control step.
                shoot_at = now - .020 - 1.e-8
            if shoot_at is not None and release_speed is None:
                first_kick = next((kick for kick in env.physical_releases
                                   if kick['contact_start_s'] >= shoot_at and confirmed_kick(kick)), None)
                if first_kick is not None:
                    release_speed = float(np.linalg.norm(first_kick['ball_velocity_m_s']))
            if cause is None and now + 1e-8 < frames / fps:
                return
            renderer.update_scene(p.data, camera=camera)
            mark_waypoint(renderer.scene)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image, 'RGBA')
            status = cause or phase
            label = LABELS.get(status, (status, status))[0 if has_chinese else 1]
            draw.rounded_rectangle((18, 18, 470, 119), radius=9, fill=(12, 23, 36, 225))
            draw.text((32, 26), f'{seed}   {label}   {now:.2f} s', font=font, fill='white')
            legend = '青色圆点  接球点 (4.6, 0)' if has_chinese else 'Cyan marker   receive waypoint (4.6, 0)'
            draw.text((32, 69), legend, font=caption, fill=(126, 240, 247, 255))
            if release_speed is not None:
                speed_label = '首次有效离脚球速' if has_chinese else 'First confirmed release'
                draw.text((32, 92), f'{speed_label}   {release_speed:.2f} m/s', font=caption, fill='white')
            if cause == 'goal':
                image.save(output / 'goal.png')
            for _ in range(1 if cause is None else fps + 1):
                writer.append_data(np.asarray(image))
            frames += 1

        result = rollout(frame)
    temporary.replace(output / 'replay.mp4')
    write_json(output / 'episode.json', dict(result, replay_provenance=provenance))
    print(f"seed={seed}, terminal={result['termination']}, sequence_goal={result['sequence_goal']}", flush=True)
    if seed in (1921102, 1921103) and not result['sequence_goal']:
        raise RuntimeError('Known successful replay did not reproduce')
    print(output.resolve(), flush=True)


def replay_viewer(env, rollout, speed):
    from expert.play import managed_viewer
    from q1_task.viewer import ViewerStateGuard

    class Restart(Exception):
        pass

    restart = Event()
    p = env.player

    def key(code):
        if code == ord('R'):
            restart.set()

    with managed_viewer(p.model, p.data, key_callback=key) as viewer:
        with viewer.lock():
            configure_camera(viewer.cam)
            mark_waypoint(viewer.user_scn)
        guard = ViewerStateGuard(p.model, p.data)
        print('MuJoCo ready. Press R to replay.', flush=True)

        def frame(_, phase, cause):
            if restart.is_set() or not viewer.is_running():
                raise Restart
            now = float(p.data.time)
            message = LABELS.get(cause or phase, (str(cause), str(cause)))[1]
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              'Phase\nSimulation time\nCyan marker\nReplay',
                              f'{message}\n{now:.2f} s\nReceive waypoint (4.6, 0)\nR'))
            if guard.sync(viewer):
                raise Restart
            remaining = origin + now / speed - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)

        while viewer.is_running():
            restart.clear()
            origin = time.monotonic()
            try:
                result = rollout(frame)
                print(f"{result['termination']}; complete sequence goal: {result['sequence_goal']}", flush=True)
            except Restart:
                continue
            while viewer.is_running() and not restart.wait(.05):
                viewer.sync()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=1921102)
    parser.add_argument('--speed', type=float, default=.75)
    parser.add_argument('--kick-envelope', type=Path, default=DEFAULT_ENVELOPE)
    parser.add_argument('--video', type=Path, help='Export MP4 and result JSON instead of opening the viewer')
    args = parser.parse_args()
    if args.seed < 0 or not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('Use a nonnegative seed and a positive playback speed')
    if not args.kick_envelope.is_file():
        parser.error(f'Expert kick envelope not found at {args.kick_envelope}; use --kick-envelope')
    envelope = KickEnvelope(json.loads(args.kick_envelope.read_text()), predict_ball=True)
    env, expert, carry, _, shooter, correction = load_models(args.seed)

    def rollout(callback):
        return run(env, args.seed, WAYPOINT, expert, carry, shooter, correction, on_frame=callback,
                   shot_transition_seconds=.20, kick_envelope=envelope)

    if args.video:
        provenance = dict(receive_sha256=sha256(RECEIVE_CHECKPOINT), ddpg_sha256=sha256(DEFAULT_DDPG),
                          kick_envelope_sha256=sha256(args.kick_envelope), residual_scale=correction.scale,
                          shot_transition_seconds=.20)
        replay_video(env, rollout, args.seed, args.video, provenance)
    else:
        replay_viewer(env, rollout, args.speed)


if __name__ == '__main__':
    main()
