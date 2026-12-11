"""Control-step adapter using the same sensor, PD and terminal rules as playback."""
import contextlib
import io
import math
import sys
import traceback
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor'))
from expert.control import BoundedSoccerPlayer
from expert.runtime import SoccerPlayer
from expert.dataset import outcome
from q1_demo.config import CHECKPOINT
from q1_demo.session import apply_scenario
from q1_train.rewards import directional_reward


class SuppliedAction(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.action = np.zeros(22, dtype=np.float32)

    def forward(self, obs, history):
        return torch.from_numpy(self.action[None])


class SteppedPlayer(BoundedSoccerPlayer):
    def observation(self):
        # Sensor RNG is advanced exactly once by prepare_observation().
        return self.prepared_observation.copy()

    def _q1_episode_end(self):
        # The adapter checks exactly once AFTER each complete control step.
        return None

    def prepare_observation(self):
        self.prepared_observation = SoccerPlayer.observation(self)
        return self.prepared_observation.copy()


class SoccerEnv:
    def __init__(self, seed, scenario='front', seconds=30, jitter=True, focus=False, reward_version='legacy'):
        self.action_source = SuppliedAction()
        with contextlib.redirect_stdout(io.StringIO()):
            self.player = SteppedPlayer(str(CHECKPOINT), seed=seed, reset_mode='reference',
                                        policy=self.action_source)
        self.scenario, self.seconds, self.jitter = scenario, seconds, jitter
        self.focus = focus
        self.reward_version = reward_version
        self.curriculum_rng = np.random.default_rng(seed + 1234567)
        self.reset_seed = seed
        p = self.player
        foot_bodies = {p.model.body(n).id for n in p.cfg['asset']['foot_names']}
        self.foot_geoms = {g for g in range(p.model.ngeom)
                           if p.model.geom_bodyid[g] in foot_bodies and p.model.geom_contype[g]}
        self.ball_geom = p.model.geom('soccer_ball').id
        self.reset()

    def reset(self):
        p = self.player
        p.training_spawns = self.scenario == 'seeded'
        p.reset_mode = 'reference' if p.training_spawns else 'default'
        p.reset_robot()
        if self.scenario != 'seeded':
            apply_scenario(p, 'front' if self.scenario in ('easy','near') else self.scenario)
            if self.scenario in ('easy','near'):
                distance = self.curriculum_rng.uniform(.7,1.) if self.scenario=='near' else self.curriculum_rng.uniform(.65, 1.4)
                lateral = .1 if self.scenario=='near' else .25
                p.data.qpos[p.ball_addr:p.ball_addr+2] = [-2 + distance, self.curriculum_rng.uniform(-lateral,lateral)]
            elif self.jitter:
                p.data.qpos[p.ball_addr:p.ball_addr+2] += self.curriculum_rng.uniform(-.2,.2,2)
                yaw = self.curriculum_rng.uniform(-.12,.12)
                p.data.qpos[p.root_addr+3:p.root_addr+7] = [math.cos(yaw/2),0,0,math.sin(yaw/2)]
            mujoco.mj_forward(p.model, p.data)
        self.first_touch = None
        self.touch_goal_distance = None
        self.max_post_progress = 0.
        self.detected = False
        self.return_sum = 0.
        self.steps = 0
        self.previous_distance = self.ball_distance()
        self.previous_goal = self.goal_distance()
        self.episode_start_seed = self.reset_seed
        return p.prepare_observation(), self.privileged()

    def ball_distance(self):
        p = self.player
        return float(np.linalg.norm(p.data.qpos[p.ball_addr:p.ball_addr+2]-p.data.qpos[p.root_addr:p.root_addr+2]))

    def goal_distance(self):
        p = self.player
        return float(np.linalg.norm(p.data.qpos[p.ball_addr:p.ball_addr+2]-[7.,0.]))

    def privileged(self):
        """Training critic only; none of these fields reaches the action network."""
        p = self.player
        rel = p.data.qpos[p.ball_addr:p.ball_addr+2]-p.data.qpos[p.root_addr:p.root_addr+2]
        v = p.model.jnt_dofadr[p.root_joint]
        return np.asarray([*(rel/7), *(p.data.qvel[v:v+3]/3), p.data.qpos[p.root_addr+2],
                           float(self.first_touch is not None), max(0.,1.-p.data.time/self.seconds)], dtype=np.float32)

    def on_physics(self):
        p = self.player
        if self.first_touch is None:
            for c in p.data.contact:
                if c.dist > 0 or c.efc_address < 0 or self.ball_geom not in c.geom:
                    continue
                partner = int(c.geom[0] if c.geom[1] == self.ball_geom else c.geom[1])
                if partner in self.foot_geoms:
                    self.first_touch = float(p.data.time)
                    self.touch_goal_distance = self.goal_distance()
                    break

    def step(self, action):
        p = self.player
        before_touch = self.first_touch
        previous_action = p.actions.copy()
        self.action_source.action = np.asarray(action, dtype=np.float32)
        for _ in range(p.decimation):
            p.step(auto_reset=False, on_physics=self.on_physics)
        self.steps += 1
        finite = all(np.isfinite(a).all() for a in (p.data.qpos,p.data.qvel,p.data.ctrl))
        cause = SoccerPlayer._q1_episode_end(p) if finite else 'invalid'
        if not cause and self.steps >= math.ceil(self.seconds/.02):
            cause = 'collector_limit'
        distance, goal = self.ball_distance(), self.goal_distance()
        if self.first_touch is not None:
            self.max_post_progress = max(self.max_post_progress, self.touch_goal_distance-goal)
        labels = outcome(cause or 'collector_limit', [self.first_touch is not None],
                         self.max_post_progress, float(p.data.time), self.first_touch)
        obs = p.prepare_observation() if finite else np.zeros(79,dtype=np.float32)
        seen = bool(obs[8] > .5)
        # Rates integrate over dt; distance terms reward progress, not oscillation.
        tilt = max(0., 1. + float(obs[2]))
        reward = .02*(.3 - 1.0*tilt - .02*float(np.square(p.data.ctrl/p.effort_limits).mean()))
        reward += 2.*float(np.clip(self.previous_distance-distance,-.1,.1)) if before_touch is None else 0.
        reward += 4.*float(np.clip(self.previous_goal-goal,-.2,.2)) if self.first_touch is not None else 0.
        reward += .1 if seen and not self.detected else 0.
        reward += 3. if before_touch is None and self.first_touch is not None else 0.
        reward -= .01*float(np.square(p.actions-previous_action).mean())
        reward += 50. if labels['verified_success'] else 0.
        reward -= 8. if cause in ('fall','invalid') else (5. if cause == 'out' else 0.)
        if self.focus and self.scenario=='near':
            # Additional stance/actuation penalties; progress and contact remain
            # necessary so standing still does not satisfy the approach metrics.
            reward -= .02*2.*tilt
            reward -= .04*float(np.square(p.actions-previous_action).mean())
            reward -= 12. if cause in ('fall','invalid') else 0.
        if self.reward_version=='directional':
            reward=directional_reward(distance_before=self.previous_distance,distance=distance,
                goal_before=self.previous_goal,goal_distance=goal,
                ball_xy=p.data.qpos[p.ball_addr:p.ball_addr+2],
                ball_velocity=p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2],
                touched=self.first_touch is not None,first_touch=before_touch is None and self.first_touch is not None,
                tilt_cost=tilt,action_delta=float(np.square(p.actions-previous_action).mean()),
                torque_fraction=float(np.square(p.data.ctrl/p.effort_limits).mean()),
                elapsed=float(p.data.time),cause=cause,verified=labels['verified_success'])
        self.detected |= seen
        self.return_sum += reward
        self.previous_distance, self.previous_goal = distance, goal
        terminated = cause in ('goal','fall','out','invalid')
        truncated = cause in ('collector_limit','timeout')
        meta = None
        if cause:
            meta = dict(scenario=self.scenario, termination=cause, **{k:labels[k] for k in
                        ('verified_success','contact','effective_kick')}, detected_ball=self.detected,
                        duration_s=float(p.data.time), shaped_return=self.return_sum)
        return obs, self.privileged(), float(reward), terminated, truncated, meta


def worker(connection, seeds, scenarios, seconds, focus=False, reward_version='legacy'):
    try:
        torch.set_num_threads(1)
        torch.manual_seed(seeds[0])
        envs = [SoccerEnv(s, n, seconds, focus=focus,reward_version=reward_version) for s,n in zip(seeds, scenarios)]
        connection.send(('ready', [(e.player.prepared_observation, e.privileged()) for e in envs]))
        while True:
            command, payload = connection.recv()
            if command == 'close':
                return
            rows = []
            for e,a in zip(envs,payload):
                o,v,r,term,trunc,meta = e.step(a)
                reset = e.reset() if term or trunc else None
                rows.append((o,v,r,term,trunc,meta,reset))
            connection.send(('step', rows))
    except BaseException:
        try:
            connection.send(('error', traceback.format_exc()))
        except (OSError, EOFError):
            pass
    finally:
        connection.close()
