"""PPO boundaries, objectives and native-physics parity."""
import copy
import contextlib
import io
import os
from pathlib import Path
import unittest

import numpy as np
import torch
import mujoco

from q1_train.ppo import advantages, clipped_policy_loss
from q1_train.environment import SoccerEnv
from q1_demo.session import apply_scenario
from q1_demo.config import CHECKPOINT
from expert.control import BoundedSoccerPlayer
from q1_train.rewards import directional_reward
from q1_demo.startup import StartupBlend


class RecordedActions(torch.nn.Module):
    """Deterministic parity fixture. No baseline weights are distributed."""
    def __init__(self, seed):
        super().__init__()
        self.actions = torch.from_numpy(np.load(Path(__file__).parent / f"fixtures/{seed}.npy",
                                                allow_pickle=False))
        self.index = 0

    def forward(self, obs, history):
        return self.actions[self.index:self.index+1]


class PPOTests(unittest.TestCase):
    def test_startup_blend_only_scales_actions_and_passes_causal_inputs(self):
        class Echo(torch.nn.Module):
            def forward(self,obs,history):
                self.seen=(obs,history)
                return torch.ones((len(obs),22))
        actor=Echo();wrapper=StartupBlend(actor,.5,.4,.02)
        obs=torch.zeros((1,79));hist=torch.zeros((1,50,79))
        outputs=[wrapper(obs,hist)[0,0].item() for _ in range(47)]
        self.assertEqual(outputs[24],0.)
        self.assertAlmostEqual(outputs[35],.5)
        self.assertEqual(outputs[45],1.)
        self.assertIs(actor.seen[0],obs)
        self.assertIs(actor.seen[1],hist)

    def test_zero_startup_durations_preserve_actions(self):
        actor=torch.nn.Identity()
        class Policy(torch.nn.Module):
            def forward(self,obs,hist):return obs[:,:22]
        obs=torch.randn(1,79);hist=torch.randn(1,50,79)
        torch.testing.assert_close(StartupBlend(Policy(),0,0)(obs,hist),obs[:,:22],atol=0,rtol=0)

    def reward(self, **changes):
        args=dict(distance_before=.6,distance=.6,goal_before=8.,goal_distance=8.,ball_xy=[-1.,0.],
            ball_velocity=[0.,0.],touched=True,first_touch=False,tilt_cost=0.,action_delta=0.,
            torque_fraction=0.,elapsed=3.,cause=None,verified=False)
        args.update(changes)
        return directional_reward(**args)

    def test_goalward_kick_scores_above_same_speed_sideways(self):
        self.assertGreater(self.reward(ball_velocity=[1.,0.]),self.reward(ball_velocity=[0.,1.]))

    def test_approach_continues_after_a_stationary_glancing_contact(self):
        self.assertGreater(self.reward(distance=.5),self.reward(distance=.6))

    def test_released_goalward_shot_does_not_reward_chasing_faster_than_ball(self):
        self.assertAlmostEqual(self.reward(distance=.5,ball_velocity=[1.,0.]),
                               self.reward(distance=.6,ball_velocity=[1.,0.]))

    def test_fall_and_out_are_penalized_and_goal_requires_verified_flag(self):
        self.assertLess(self.reward(cause='fall'),self.reward())
        self.assertLess(self.reward(cause='out'),self.reward())
        self.assertEqual(self.reward(verified=True)-self.reward(),50.)

    def test_truncation_bootstraps_but_does_not_cross_reset(self):
        rewards=torch.tensor([[1.],[100.]])
        values=torch.zeros_like(rewards)
        next_values=torch.tensor([[5.],[7.]])
        terminal=torch.tensor([[False],[True]])
        done=torch.ones_like(terminal)
        adv,ret=advantages(rewards,values,next_values,terminal,done,gamma=.9,lam=.95)
        torch.testing.assert_close(adv,torch.tensor([[5.5],[100.]]))

    def test_positive_advantage_stops_at_clip(self):
        logp=torch.tensor([np.log(1.5)],requires_grad=True)
        loss=clipped_policy_loss(logp,torch.zeros(1),torch.ones(1))
        loss.backward()
        self.assertAlmostEqual(float(loss.detach()),-1.2,places=6)
        self.assertEqual(float(logp.grad),0.)

    def test_raw_action_log_probability_is_not_clipped_action_log_probability(self):
        dist=torch.distributions.Normal(torch.tensor([.9]),torch.tensor([.2]))
        raw=torch.tensor([1.3])
        self.assertNotEqual(float(dist.log_prob(raw)),float(dist.log_prob(raw.clamp(-1,1))))

    def compare_episode(self, seed, scenario, expected):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        fixture = None if CHECKPOINT.is_file() else RecordedActions(seed)
        with contextlib.redirect_stdout(io.StringIO()):
            original=BoundedSoccerPlayer(str(CHECKPOINT),seed=seed,policy=fixture,
                reset_mode='reference' if scenario=='seeded' else 'default',training_spawns=scenario=='seeded')
        apply_scenario(original,scenario)
        env=SoccerEnv(seed,'front',seconds=30,jitter=False)
        p=env.player
        p.data.qpos[:]=original.data.qpos
        p.data.qvel[:]=original.data.qvel
        p.data.qacc_warmstart[:]=original.data.qacc_warmstart
        p.rng.bit_generator.state=copy.deepcopy(original.rng.bit_generator.state)
        p.ball_delay=original.ball_delay
        p.history[:]=0
        p.ball_history[:]=0
        mujoco.mj_forward(p.model,p.data)
        env.previous_distance=env.ball_distance()
        env.previous_goal=env.goal_distance()
        obs=p.prepare_observation()
        recorded = []
        for step in range(1500):
            if fixture is not None:
                fixture.index = step
            hist=np.repeat(obs[None],50,axis=0) if step==0 else np.concatenate((obs[None],p.history[:-1]),0)
            with torch.no_grad():
                action=original.policy(torch.from_numpy(obs[None]),torch.from_numpy(hist[None]))[0].numpy()
            recorded.append(action.copy())
            for _ in range(original.decimation):
                self.assertIsNone(original.step(auto_reset=False))
            # Original checks at next control boundary. Check it once here and
            # stop before another step if terminated.
            cause=None
            # Read terminal status on a shadow counter to avoid doubling holds.
            hold=original.goal_hold_steps
            cause=original._q1_episode_end()
            original.goal_hold_steps=hold
            obs,priv,reward,term,trunc,meta=env.step(action)
            np.testing.assert_allclose(p.data.qpos,original.data.qpos,atol=1e-11,rtol=0)
            np.testing.assert_allclose(p.data.qvel,original.data.qvel,atol=1e-10,rtol=0)
            np.testing.assert_array_equal(p.history,original.history)
            if cause:
                self.assertTrue(term)
                self.assertEqual(meta['termination'],cause)
                self.assertEqual(cause,expected)
                self.assertEqual(meta['verified_success'],expected=='goal')
                if fixture is not None:
                    self.assertEqual(len(recorded), len(fixture.actions))
                elif os.environ.get("RECORD_PARITY_FIXTURES") == "1":
                    np.save(Path(__file__).parent / f"fixtures/{seed}.npy", recorded, allow_pickle=False)
                break
        else:
            self.fail('Expected baseline seed to reach its known terminal boundary')

    def test_environment_matches_expert_physics_and_causal_history(self):
        self.compare_episode(100021,'front','fall')

    def test_goal_hold_and_real_contact_match_playback(self):
        self.compare_episode(100025,'seeded','goal')


if __name__=='__main__':
    unittest.main()
