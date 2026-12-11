"""Training state restores preserve physics/history and erase earlier task credit."""
import unittest
import numpy as np
import torch
from q1_task.environment import MatchEnv
from q1_task.shot_states import capture,restore
from q1_task.tactics import HybridPolicy


class RollingShotTests(unittest.TestCase):
    def test_shooter_uses_real_sensor_history_and_never_hidden_ball_coordinates(self):
        class Spy(torch.nn.Module):
            def __init__(self,value):super().__init__();self.value=value;self.seen=None
            def forward(self,obs,history):
                self.seen=(obs,history)
                return torch.full((1,22),self.value)
        dribbler,expert,shooter=Spy(1.),Spy(2.),Spy(3.)
        policy=HybridPolicy(dribbler,expert,shooter=shooter)
        obs=torch.zeros((1,79));obs[0,6]=.9;obs[0,8]=1.;obs[0,9]=3.9;obs[0,11]=1.
        history=torch.randn((1,50,79))
        torch.testing.assert_close(policy(obs,history),torch.full((1,22),3.))
        self.assertEqual(policy.active_skill,'shooter')
        self.assertIs(shooter.seen[0],obs);self.assertIs(shooter.seen[1],history)
        hidden=obs.clone();hidden[0,8]=0.;hidden[0,6:8]=1000.
        fresh_policy=HybridPolicy(dribbler,expert,shooter=shooter)
        torch.testing.assert_close(fresh_policy(hidden,history),torch.full((1,22),2.))
        self.assertEqual(fresh_policy.active_skill,'expert')

    def test_restored_state_has_identical_next_control_step(self):
        source=MatchEnv(1450001,'dribble',seconds=2.)
        obs=source.player.prepared_observation.copy()
        history=np.repeat(obs[None],50,0)
        for _ in range(15):
            obs,cause=source.step(np.zeros(22,dtype=np.float32))
            self.assertIsNone(cause)
            history=np.concatenate((obs[None],history[:-1]),0)
        frame=capture(source,obs,history,1450001)
        restored=MatchEnv(1450002,'dribble',seconds=2.)
        actual_obs,actual_history=restore(restored,frame)
        np.testing.assert_array_equal(actual_obs,obs)
        np.testing.assert_array_equal(actual_history,history)
        np.testing.assert_array_equal(restored.player.history,source.player.history)
        action=np.linspace(-.02,.02,22,dtype=np.float32)
        next_original,cause_original=source.step(action)
        next_restored,cause_restored=restored.step(action)
        self.assertEqual(cause_original,cause_restored)
        np.testing.assert_allclose(restored.player.data.qpos,source.player.data.qpos,atol=1e-11,rtol=0)
        np.testing.assert_allclose(restored.player.data.qvel,source.player.data.qvel,atol=1e-10,rtol=0)
        np.testing.assert_allclose(next_restored,next_original,atol=1e-7,rtol=0)

    def test_training_reset_cannot_inherit_dribble_or_kick_credit(self):
        env=MatchEnv(1450003,'dribble',seconds=2.)
        obs=env.player.prepared_observation.copy()
        frame=capture(env,obs,np.repeat(obs[None],50,0),1450003)
        env.first_touch=.1;env.touch_events=7;env.dribble_m=2.;env.controlled_seconds=3.
        env.physical_releases=[{'kick_confirmed':True}];env.pending_end='goal'
        restore(env,frame)
        self.assertIsNone(env.first_touch);self.assertEqual(env.touch_events,0)
        self.assertEqual(env.dribble_m,0.);self.assertEqual(env.controlled_seconds,0.)
        self.assertEqual(env.physical_releases,[]);self.assertIsNone(env.pending_end)


if __name__=='__main__':unittest.main()
