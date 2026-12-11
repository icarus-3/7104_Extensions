"""A whole-ball goal cannot be revoked by a later rebound."""
from types import SimpleNamespace
import unittest

from q1_task.football_termination import FootballTermination


class NativeStub:
    def _q1_episode_end(self):
        return self.native_result


class Player(FootballTermination, NativeStub):
    def __init__(self, event=None, event_time=None, now=10., native=None):
        self.football_referee = SimpleNamespace(event=event, event_time=event_time)
        self.data = SimpleNamespace(time=now)
        self.cfg = dict(rewards=dict(episode_length_s=60.))
        self.native_result = native


class FootballTerminationTests(unittest.TestCase):
    def test_centre_only_goal_does_not_score_without_whole_ball_event(self):
        self.assertIsNone(Player(native='goal')._q1_episode_end())

    def test_centre_only_out_does_not_end_before_whole_ball_crossing(self):
        self.assertIsNone(Player(native='out')._q1_episode_end())

    def test_rebound_during_stability_observation_does_not_cancel_goal(self):
        p = Player('goal', 2., now=2.4, native='out')
        self.assertIsNone(p._q1_episode_end())
        p.data.time = 3.02
        self.assertEqual(p._q1_episode_end(), 'goal')

    def test_whole_ball_touchline_event_is_terminal(self):
        self.assertEqual(Player('throw_in', 9.99)._q1_episode_end(), 'out')

    def test_goal_before_deadline_keeps_its_post_goal_stability_window(self):
        p = Player('goal', 59.6, now=60.2, native='timeout')
        self.assertIsNone(p._q1_episode_end())
        p.data.time = 60.62
        self.assertEqual(p._q1_episode_end(), 'goal')

    def test_goal_after_episode_deadline_is_timeout(self):
        self.assertEqual(Player('goal', 60.01, now=60.02)._q1_episode_end(), 'timeout')

    def test_fall_remains_a_task_failure_after_a_legal_goal(self):
        p = Player('goal', 2., now=2.4, native='fall')
        self.assertEqual(p._q1_episode_end(), 'fall')
        self.assertEqual(p.football_referee.event, 'goal')


if __name__ == '__main__':
    unittest.main()
