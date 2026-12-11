"""Capture the first physically realized shooting handoff from each incoming pass."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .receive_and_shoot import ARRIVAL_CARRY, CHECKPOINT, MatchEnv, load_actor, pass_layout, run_episode, sha256, write_json
from q1_task.dribble import CarryPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--trials', type=int, required=True)
    parser.add_argument('--target-frames', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.trials, args.target_frames) < 1:
        parser.error('Use positive trial and frame counts')
    torch.set_num_threads(2)
    env = MatchEnv(args.seed, 'dribble', 6.)
    carry = load_actor(ARRIVAL_CARRY, env.player.cfg)
    receiver = load_actor(CHECKPOINT, env.player.cfg)
    frames, attempted = [], []
    for seed in range(args.seed, args.seed+args.trials):
        frame = run_episode(env, seed, pass_layout(seed), CarryPolicy(carry, receiver), capture_handoff=True)
        attempted.append(seed)
        if frame is not None:
            frames.append(frame)
        if len(attempted)%10 == 0 or len(frames) == args.target_frames:
            print(f'{len(frames)} handoffs from {len(attempted)} incoming passes', flush=True)
        if len(frames) == args.target_frames:
            break
    if not frames:
        raise RuntimeError('No shooting handoffs reached')
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output/'states.npz', **{key: np.stack([frame[key] for frame in frames]) for key in frames[0]})
    write_json(args.output/'manifest.json', dict(
        frames=len(frames), source_seeds=[int(f['source_seed']) for f in frames],
        attempted_seeds=attempted, collector_seconds=6, handoff_blend_seconds=.12,
        scope='Simulation; first eligible shooting handoff after a physically received incoming pass',
        carry_sha256=sha256(ARRIVAL_CARRY), navigator_sha256=sha256(CHECKPOINT),
    ))


if __name__ == '__main__':
    main()
