"""Recover observed approach stalls with the existing command-driven walking actor.

The controller receives only the original 79 sensor features. Command features
stay in the motor's private history; they never become ball detections. The
original student checkpoint, PD limits, simulation and terminal rules are kept.
"""
from collections import deque
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from expert.control import BoundedSoccerPlayer
from expert.runtime import ROOT as EXPERT_ROOT
from .locomotion import MovementPolicy
from .navigation import SensedBall, wrap


class ApproachRecovery(torch.nn.Module):
    def __init__(self, student):
        super().__init__()
        self.student = student
        self.motor = MovementPolicy(student, angle=.35)
        self.reset_state()

    def reset_state(self):
        self.observer = SensedBall()
        self.samples = deque(maxlen=201)
        self.steps = 0
        self.active = False
        self.started = 0.
        self.cooldown_until = 0.
        self.attempts = 0
        self.blend = 0.
        self.braking = 1.
        self.steering = 0.
        self.speed = 0.
        self.previous_robot = None
        self.events = []
        self.recovery_frames = 0
        self.motor.command_history = None
        self.motor.steps = 0

    def _stop(self, time_s, reason):
        self.active = False
        self.cooldown_until = time_s + 2.
        self.events.append(dict(time_s=time_s, event='release', reason=reason))

    def forward(self, obs, history):
        if len(obs) != 1:
            raise ValueError('Approach recovery is a per-robot runtime controller')
        time_s = self.steps * .02
        self.steps += 1
        raw = obs[0].detach().cpu().numpy()
        yaw = math.atan2(float(raw[12]), float(raw[11]))
        rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                             [math.sin(yaw), math.cos(yaw)]])
        robot = np.array([7., 0.]) - rotation @ raw[9:11]
        if self.previous_robot is not None:
            self.speed = .8 * self.speed + .2 * float(np.linalg.norm(robot-self.previous_robot)/.02)
        self.previous_robot = robot.copy()
        self.observer.update(raw, robot, yaw, time_s)
        ball = self.observer.point
        fresh = ball is not None and time_s-self.observer.last_seen <= .3
        distance = float(np.linalg.norm(ball-robot)) if ball is not None else math.inf
        self.samples.append((robot.copy(), None if ball is None else ball.copy(), yaw))
        upright = -float(raw[2]) > .8
        stalled = False
        if len(self.samples) == self.samples.maxlen:
            old_robot, old_ball, old_yaw = self.samples[0]
            positions = np.asarray([sample[0] for sample in self.samples])
            yaw_span = max(abs(wrap(sample[2]-old_yaw)) for sample in self.samples)
            stalled = (old_ball is not None and fresh and upright
                       and np.linalg.norm(positions-old_robot, axis=1).max() < .08
                       and np.linalg.norm(ball-old_ball) < .3
                       and yaw_span < .25)
        # Walking through a ball on the far side of the robot can push it away
        # from the attacking goal. Leave such positioning to the soccer policy.
        goalward = (ball is not None and float((ball-robot) @ (np.array([7., 0.])-ball)) > 0.)
        if (not self.active and self.blend == 0. and self.attempts < 3
                and time_s >= max(6., self.cooldown_until)
                and stalled and goalward and .55 < distance < 3.):
            self.active = True
            self.started = time_s
            self.attempts += 1
            self.braking = 1.
            self.steering = 0.
            self.motor.command_history = None
            self.events.append(dict(time_s=time_s, event='activate',
                                    estimated_ball_distance_m=distance))

        if self.active:
            direction = ball-robot
            direction /= max(float(np.linalg.norm(direction)), 1e-9)
            ball_heading = math.atan2(direction[1], direction[0])
            desired = ball_heading
            # A calibrated walking command avoids the student's stationary
            # equilibrium; the pulse duration and action blend limit takeover.
            braking = .35
            heading_good = abs(wrap(ball_heading-yaw)) < .6
            if distance < .6 and heading_good and time_s-self.observer.last_seen < .6:
                self._stop(time_s, 'near_ball_aligned')
            elif not upright:
                self._stop(time_s, 'balance_guard')
            elif time_s-self.observer.last_seen > 1.:
                self._stop(time_s, 'lost_ball')
            elif time_s-self.started >= 5.:
                self._stop(time_s, 'duration_limit')
            else:
                self.braking += float(np.clip(braking-self.braking, -.01, .01))
                steering = float(np.clip(1.2*wrap(desired-yaw)-.12*float(raw[5]), -.35, .35))
                self.steering += float(np.clip(steering-self.steering, -.02, .02))

        self.blend = float(np.clip(self.blend + (.05 if self.active else -.05), 0., 1.))
        original = self.student(obs, history)
        if self.blend == 0.:
            return original
        self.recovery_frames += 1
        commanded = self.motor.command_action(obs, self.steering, self.braking)
        return original*(1.-self.blend) + commanded*self.blend


class RecoveryStudentPlayer(BoundedSoccerPlayer):
    def __init__(self, checkpoint, seed=42, reset_mode='reference'):
        checkpoint = Path(checkpoint).resolve()
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved.get('format') != 'primebot_supermimic_soccer_v1':
            raise ValueError('An official student checkpoint is required')
        cfg = yaml.safe_load((EXPERT_ROOT/'configs/Q1.yaml').read_text())
        from q1_soccer.models import VisionPolicy, RuntimePolicy
        actor = VisionPolicy(cfg)
        actor.load_state_dict(saved['actor'], strict=True)
        controller = ApproachRecovery(RuntimePolicy(actor))
        super().__init__(seed=seed, reset_mode=reset_mode, policy=controller)

    def reset_robot(self):
        super().reset_robot()
        if isinstance(self.policy, ApproachRecovery):
            self.policy.reset_state()


def main():
    import argparse
    from expert.play import run
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint', type=Path, required=True)
    cli.add_argument('--seed', type=int, default=100345)
    cli.add_argument('--headless', action='store_true')
    cli.add_argument('--steps', type=int)
    cli.add_argument('--out-video', type=Path)
    args = cli.parse_args()
    if args.steps is not None and args.steps <= 0:
        cli.error('--steps must be positive')
    torch.set_num_threads(1)
    player = RecoveryStudentPlayer(args.checkpoint, args.seed)
    run(sim=player, headless=args.headless, steps=args.steps, out_video=args.out_video)


if __name__ == '__main__':
    main()
