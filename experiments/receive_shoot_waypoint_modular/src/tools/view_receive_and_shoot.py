"""Show an actual incoming-pass episode in the interactive MuJoCo viewer."""
import argparse
import math
from pathlib import Path
from threading import Event
import time

import mujoco
import torch

from expert.play import managed_viewer
from q1_task.dribble import CarryPolicy
from q1_task.shot_audit import confirmed_kick
from q1_task.viewer import ViewerStateGuard
from .receive_and_shoot import ARRIVAL_CARRY, CHECKPOINT, ROOT, SHOT, MatchEnv, load_actor, pass_layout, run_episode, sha256
from .shot_ddpg import FORMAT, ShotPolicy, actor_model


class ViewerInterrupted(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=1834026)
    parser.add_argument('--speed', type=float, default=.8)
    parser.add_argument('--shot-ddpg', type=Path,
                        default=ROOT/'logs/shot-ddpg-receive-20261204-URCsBW/model/best.pt')
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('--speed must be positive and finite')

    torch.set_num_threads(2)
    env = MatchEnv(args.seed, 'dribble', 18.)
    p = env.player
    expert = load_actor(CHECKPOINT, p.cfg)
    carry = load_actor(ARRIVAL_CARRY, p.cfg)
    shot = load_actor(SHOT, p.cfg)
    correction = torch.load(args.shot_ddpg, map_location='cpu', weights_only=True)
    if correction.get('format') != FORMAT or correction.get('shooter_sha256') != sha256(SHOT):
        raise ValueError('DDPG weights do not match this base shooter')
    actor = actor_model()
    actor.load_state_dict(correction['actor'])
    shooter = ShotPolicy(actor, shot)

    restart = Event()

    def on_key(key):
        if key == ord('R'):
            restart.set()

    with managed_viewer(p.model, p.data, key_callback=on_key) as viewer:
        guard = ViewerStateGuard(p.model, p.data)
        with viewer.lock():
            viewer.cam.lookat[:] = [4.8, 0., .24]
            viewer.cam.distance = 6.
            viewer.cam.azimuth = 108.
            viewer.cam.elevation = -29.
        print('MuJoCo viewer opened. Drag to orbit, scroll to zoom, R to replay.', flush=True)

        def frame(env, received, handoff, cause):
            if restart.is_set() or not viewer.is_running():
                raise ViewerInterrupted
            now = float(p.data.time)
            phase = 'Receiving'
            if received is not None:
                phase = 'Controlled pass'
            if handoff is not None:
                phase = 'DDPG on shot'
                if any(confirmed_kick(r) and r['contact_start_s'] >= handoff for r in env.physical_releases):
                    phase = 'Confirmed kick'
            if cause is not None:
                phase = 'Legal goal' if cause=='goal' else cause
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              'Q1 | Sim time\nPhase\nSeed\nReplay',
                              f'{now:.2f}s\n{phase}\n{args.seed}\nR'))
            if guard.sync(viewer):
                restart.set()
                raise ViewerInterrupted
            remaining = elapsed_origin + now/args.speed - time.monotonic()
            if remaining > 0.:
                time.sleep(remaining)

        while viewer.is_running():
            restart.clear()
            elapsed_origin = time.monotonic()
            try:
                result = run_episode(env, args.seed, pass_layout(args.seed), CarryPolicy(carry, expert),
                                     shooter, on_frame=frame)
                print(f"RESULT seed={args.seed} termination={result['termination']} "
                      f"receive_then_goal={result['receive_then_goal']}. Press R to replay.", flush=True)
            except ViewerInterrupted:
                if not viewer.is_running():
                    break
            while viewer.is_running() and not restart.wait(.05):
                viewer.sync()


if __name__ == '__main__':
    main()
