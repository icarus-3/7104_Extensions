"""Search commands reach the actor, and viewer resets cannot mix two episodes."""
import unittest
import mujoco
import numpy as np
import torch
from q1_task.environment import MatchEnv
from q1_task.tactics import HybridPolicy
from q1_task.viewer import ViewerStateGuard


class Spy(torch.nn.Module):
    def __init__(self,value):
        super().__init__();self.value=value;self.seen=None
    def forward(self,obs,history):
        self.seen=(obs,history)
        return torch.full((1,22),self.value)


class ActiveSearchTests(unittest.TestCase):
    def observation(self,visible=False,distance=.9):
        obs=torch.zeros((1,79));obs[0,9]=9.;obs[0,11]=1.
        if visible:obs[0,8]=1.;obs[0,6]=distance
        return obs

    def test_search_waypoint_reaches_action_policy_and_causal_history(self):
        dribbler,expert=Spy(1.),Spy(2.)
        policy=HybridPolicy(dribbler,expert,navigation_mode='active')
        obs=self.observation();history=obs[:,None].repeat(1,50,1)
        policy(obs,history)
        self.assertEqual(policy.active_skill,'navigate_search')
        commanded,command_history=expert.seen
        expected=torch.tensor([2.5*np.cos(1.1),2.5*np.sin(1.1)],dtype=torch.float32)
        torch.testing.assert_close(commanded[0,9:11],expected)
        torch.testing.assert_close(command_history[0,0],commanded[0])
        torch.testing.assert_close(obs[0,9:11],torch.tensor([9.,0.]))
        self.assertIsNone(dribbler.seen)

    def test_active_approach_does_not_select_dribbler_a_metre_away(self):
        obs=self.observation(True);history=obs[:,None].repeat(1,50,1)
        dribbler,expert=Spy(1.),Spy(2.)
        active=HybridPolicy(dribbler,expert,navigation_mode='active')
        torch.testing.assert_close(active(obs,history),torch.full((1,22),2.))
        self.assertEqual(active.last_decision.phase,'APPROACH')
        self.assertEqual(active.active_skill,'navigate_approach')
        self.assertAlmostEqual(float(torch.linalg.vector_norm(expert.seen[0][0,9:11])),8.,places=5)
        legacy=HybridPolicy(dribbler,expert)
        torch.testing.assert_close(legacy(obs,history),torch.full((1,22),1.))

    def test_viewer_reset_restores_last_coherent_state_before_ending_attack(self):
        env=MatchEnv(1760001,'behind',seconds=60.);p=env.player;p.data.time=41.9
        before=(p.data.qpos.copy(),p.data.qvel.copy(),float(p.data.time))
        class ResetViewer:
            def sync(self):mujoco.mj_resetData(p.model,p.data)
        self.assertTrue(ViewerStateGuard(p.model,p.data).sync(ResetViewer()))
        np.testing.assert_array_equal(p.data.qpos,before[0])
        np.testing.assert_array_equal(p.data.qvel,before[1])
        self.assertEqual(float(p.data.time),before[2])
        self.assertEqual(env.touch_events,0);self.assertIsNone(env.first_touch)

    def test_target_behind_body_uses_gentle_turn_before_forward_approach(self):
        dribbler,expert=Spy(1.),Spy(2.)
        policy=HybridPolicy(dribbler,expert,navigation_mode='active')
        obs=self.observation(True,distance=-4.)
        policy(obs,obs[:,None].repeat(1,50,1))
        self.assertEqual(policy.active_skill,'navigate_approach')
        self.assertAlmostEqual(float(torch.linalg.vector_norm(expert.seen[0][0,9:11])),2.5,places=5)

    def test_recovery_waits_for_observed_stall_before_redirecting(self):
        dribbler,expert=Spy(1.),Spy(2.)
        policy=HybridPolicy(dribbler,expert,navigation_mode='recover')
        obs=self.observation(True);history=obs[:,None].repeat(1,50,1)
        torch.testing.assert_close(policy(obs,history),torch.full((1,22),1.))
        for _ in range(150):policy(obs,history)
        self.assertEqual(policy.recovery_count,1)
        self.assertEqual(policy.active_skill,'recover_approach')
        self.assertIsNotNone(expert.seen)

    def test_moving_robot_keeps_original_actor_in_recovery_mode(self):
        dribbler,expert=Spy(1.),Spy(2.)
        policy=HybridPolicy(dribbler,expert,navigation_mode='recover')
        obs=self.observation(True);history=obs[:,None].repeat(1,50,1)
        for step in range(175):
            obs=obs.clone();obs[0,9]=9.-step*.004
            policy(obs,history)
        self.assertEqual(policy.recovery_count,0)
        self.assertEqual(policy.active_skill,'dribble')
        self.assertIsNone(expert.seen)

    def test_learned_search_uses_raw_observations_only_during_stalled_search(self):
        dribbler,expert,searcher=Spy(1.),Spy(2.),Spy(3.)
        policy=HybridPolicy(dribbler,expert,navigation_mode='recover',searcher=searcher)
        obs=self.observation();history=obs[:,None].repeat(1,50,1)
        for _ in range(151):result=policy(obs,history)
        torch.testing.assert_close(result,torch.full((1,22),3.))
        self.assertEqual(policy.active_skill,'learned_search')
        self.assertIs(searcher.seen[0],obs);self.assertIs(searcher.seen[1],history)
        visible=self.observation(True,distance=4.)
        torch.testing.assert_close(policy(visible,history),torch.full((1,22),3.))
        policy(visible,history)
        torch.testing.assert_close(policy(visible,history),torch.full((1,22),2.))
        self.assertEqual(policy.active_skill,'expert')

    def test_search_stage_requires_real_camera_geometry_and_sensed_visibility(self):
        from q1_task.shot_states import capture
        from q1_task.visual_search import SearchEnv,camera_sees_ball
        from expert.runtime import quat_mul,quat_rotate
        source=MatchEnv(1960001,'behind');obs=source.player.prepared_observation.copy()
        frame=capture(source,obs,np.repeat(obs[None],50,0),1960001)
        stage=SearchEnv(1,[frame],seconds=20.);p=stage.env.player
        sensor=obs.copy();sensor[8]=1.
        stage.env.step=lambda action:(sensor.copy(),None)
        camera=p.data.sensor('camera_orientation').data[[1,2,3,0]]
        forward=quat_rotate(quat_mul(camera,[.5]*4),np.array([0.,0.,1.]))
        origin=p.data.sensor('camera_position').data.copy()
        p.data.qpos[p.ball_addr:p.ball_addr+3]=origin-forward*2.
        mujoco.mj_forward(p.model,p.data);self.assertFalse(camera_sees_ball(p))
        for _ in range(3):self.assertIsNone(stage.step(np.zeros(22))[5])
        p.data.qpos[p.ball_addr:p.ball_addr+3]=origin+forward*2.
        mujoco.mj_forward(p.model,p.data);self.assertTrue(camera_sees_ball(p))
        sensor[8]=0.
        for _ in range(3):self.assertIsNone(stage.step(np.zeros(22))[5])
        sensor[8]=1.
        for _ in range(3):result=stage.step(np.zeros(22))
        self.assertTrue(result[5]['visual_search_success'])
        self.assertFalse(result[5]['verified_success']);self.assertFalse(result[5]['full_task_evaluated'])

    def test_goal_area_uses_gentle_command_instead_of_new_search_actor(self):
        dribbler,expert,searcher=Spy(1.),Spy(2.),Spy(3.)
        policy=HybridPolicy(dribbler,expert,navigation_mode='recover',searcher=searcher)
        obs=self.observation();obs[0,9]=1.1
        history=obs[:,None].repeat(1,50,1)
        torch.testing.assert_close(policy(obs,history),torch.full((1,22),2.))
        self.assertEqual(policy.active_skill,'navigate_search')
        self.assertIsNone(searcher.seen);self.assertEqual(policy.recovery_count,0)

    def test_ordinary_viewer_sync_does_not_change_physics(self):
        env=MatchEnv(1760002,'behind',seconds=60.);p=env.player
        before=p.data.qpos.copy()
        class PlainViewer:
            def sync(self):pass
        self.assertFalse(ViewerStateGuard(p.model,p.data).sync(PlainViewer()))
        np.testing.assert_array_equal(p.data.qpos,before)


if __name__=='__main__':unittest.main()
