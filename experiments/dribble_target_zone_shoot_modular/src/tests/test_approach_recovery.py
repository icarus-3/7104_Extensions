"""Runtime recovery must preserve sensing, normal actions and episode isolation."""
import math
import unittest

import numpy as np
import torch

from q1_task.approach_recovery import ApproachRecovery


class SensorActor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.last_obs = None

    def forward(self, obs, history):
        self.last_obs = obs.clone()
        return obs[:, 57:79] + obs[:, 6:7]*.01


def sensed(robot=(0., 0.), ball=(1.3, 0.), visible=True, yaw=0.):
    obs = torch.zeros(1, 79)
    obs[0, 2] = -1.
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, s], [-s, c]])
    obs[0, 6:8] = torch.tensor(rotation@(np.asarray(ball)-robot), dtype=obs.dtype)
    obs[0, 8] = float(visible)
    obs[0, 9:11] = torch.tensor(rotation@(np.array([7., 0.])-robot), dtype=obs.dtype)
    obs[0, 11:13] = torch.tensor([c, s])
    return obs


def apply(policy, obs):
    return policy(obs, obs[:, None].repeat(1, 50, 1))


class ApproachRecoveryTests(unittest.TestCase):
    def test_normal_action_and_raw_observation_are_exactly_preserved(self):
        actor = SensorActor()
        policy = ApproachRecovery(actor)
        obs = sensed()
        original = obs.clone()
        expected = actor(obs, None)
        for _ in range(20):
            torch.testing.assert_close(apply(policy, obs), expected, rtol=0, atol=0)
        torch.testing.assert_close(obs, original, rtol=0, atol=0)
        self.assertEqual(policy.events, [])

    def test_hidden_ball_values_cannot_start_recovery(self):
        policy = ApproachRecovery(SensorActor())
        obs = sensed(visible=False)
        obs[0, 6:8] = torch.tensor([999., -999.])
        for _ in range(410):
            apply(policy, obs)
        self.assertFalse(policy.active)
        self.assertIsNone(policy.observer.point)
        self.assertEqual(policy.events, [])

    def test_a_robot_making_progress_is_not_recovered(self):
        policy = ApproachRecovery(SensorActor())
        for i in range(410):
            apply(policy, sensed(robot=(i*.003, 0.), ball=(2.5, 0.)))
        self.assertEqual(policy.events, [])

    def test_moving_ball_does_not_authorize_a_stall_recovery(self):
        policy = ApproachRecovery(SensorActor())
        for i in range(350):
            apply(policy, sensed(ball=(1.3+i*.006, 0.)))
        self.assertEqual(policy.events, [])

    def test_private_motor_commands_do_not_refresh_ball_memory(self):
        actor = SensorActor()
        policy = ApproachRecovery(actor)
        raw = sensed()
        for _ in range(320):
            apply(policy, raw)
        self.assertTrue(policy.active)
        last_seen = policy.observer.last_seen
        hidden = sensed(visible=False)
        original = hidden.clone()
        for _ in range(60):
            apply(policy, hidden)
        self.assertEqual(policy.observer.last_seen, last_seen)
        self.assertFalse(policy.active)
        self.assertEqual(policy.events[-1]['reason'], 'lost_ball')
        torch.testing.assert_close(hidden, original, rtol=0, atol=0)

    def test_loss_of_balance_releases_the_motor_with_a_blend(self):
        policy = ApproachRecovery(SensorActor())
        obs = sensed()
        for _ in range(330):
            apply(policy, obs)
        previous = policy.blend
        tilted = obs.clone()
        tilted[0, 2] = -.5
        apply(policy, tilted)
        self.assertFalse(policy.active)
        self.assertEqual(policy.events[-1]['reason'], 'balance_guard')
        self.assertGreater(policy.blend, 0.)
        self.assertAlmostEqual(previous-policy.blend, .05)

    def test_episode_reset_clears_memory_commands_and_attempts(self):
        policy = ApproachRecovery(SensorActor())
        for _ in range(320):
            apply(policy, sensed())
        self.assertIsNotNone(policy.motor.command_history)
        policy.reset_state()
        self.assertEqual(policy.steps, 0)
        self.assertEqual(policy.attempts, 0)
        self.assertEqual(policy.events, [])
        self.assertEqual(len(policy.samples), 0)
        self.assertIsNone(policy.motor.command_history)
        self.assertIsNone(policy.observer.point)

    def test_a_closed_loop_motion_is_not_a_stationary_stall(self):
        policy = ApproachRecovery(SensorActor())
        for i in range(450):
            x = .12*math.sin(2*math.pi*i/200)
            apply(policy, sensed(robot=(x, 0.), ball=(1.3, 0.)))
        self.assertEqual(policy.events, [])

    def test_recovery_does_not_push_away_from_the_attacking_goal(self):
        policy = ApproachRecovery(SensorActor())
        for _ in range(400):
            apply(policy, sensed(robot=(2.5, 0.), ball=(1.3, 0.), yaw=math.pi))
        self.assertEqual(policy.events, [])


if __name__ == '__main__':
    unittest.main()
