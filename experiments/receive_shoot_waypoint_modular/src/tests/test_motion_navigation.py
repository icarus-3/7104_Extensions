"""Navigation cannot substitute command features for sensed ball detections."""
import math
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
from q1_task.navigation import SensedBall,MotionTactics,MotionFootballPolicy,wrap
from q1_task.report import compare


class Spy(torch.nn.Module):
    def __init__(self,value):super().__init__();self.value=value;self.seen=None
    def forward(self,obs,history):
        self.seen=obs.clone(),history.clone()
        return torch.full((1,22),self.value)


def sensed(robot=(0.,0.),yaw=0.,ball=(.6,0.),visible=True):
    obs=np.zeros(79,dtype=np.float32);obs[2]=-1.
    c,s=math.cos(yaw),math.sin(yaw);rotation=np.array([[c,s],[-s,c]])
    obs[9:11]=rotation@(np.array([7.,0.])-robot);obs[11:13]=[c,s]
    obs[6:8]=rotation@(np.array(ball)-robot);obs[8]=float(visible)
    return obs


class MotionNavigationTests(unittest.TestCase):
    def test_hidden_coordinates_do_not_change_search(self):
        a,b=MotionTactics(),MotionTactics()
        one=sensed(visible=False);two=one.copy();two[6:8]=[999.,-999.]
        da,db=a.update(one,0.),b.update(two,0.)
        self.assertEqual(da.phase,'SEARCH');self.assertIsNone(da.estimated_ball)
        np.testing.assert_array_equal(da.waypoint,db.waypoint)
        self.assertEqual(da.desired_heading,db.desired_heading)

    def test_confirmation_requires_consecutive_real_visible_frames(self):
        memory=SensedBall();obs=sensed()
        memory.update(obs,np.zeros(2),0.,0.)
        memory.update(obs,np.zeros(2),0.,.02);self.assertIsNone(memory.point)
        hidden=obs.copy();hidden[8]=0.;memory.update(hidden,np.zeros(2),0.,.04)
        for t in (.06,.08):memory.update(obs,np.zeros(2),0.,t)
        self.assertIsNone(memory.point)
        memory.update(obs,np.zeros(2),0.,.1)
        np.testing.assert_allclose(memory.point,[.6,0.],atol=1e-6)

    def test_motor_command_visibility_never_becomes_a_detection(self):
        motor,dribbler=Spy(.2),Spy(.1)
        policy=MotionFootballPolicy(dribbler,motor,navigation_only=True)
        obs=torch.from_numpy(sensed(visible=False)[None]);original=obs.clone()
        history=obs[:,None].repeat(1,50,1)
        for _ in range(10):policy(obs,history)
        self.assertEqual(float(motor.seen[0][0,8]),1.)
        self.assertIsNone(policy.last_decision.estimated_ball)
        self.assertEqual(policy.last_decision.phase,'SEARCH')
        self.assertIsNone(dribbler.seen)
        torch.testing.assert_close(obs,original)

    def test_navigation_stage_does_not_dispatch_football_actor(self):
        motor,dribbler=Spy(.2),Spy(.1)
        policy=MotionFootballPolicy(dribbler,motor,navigation_only=True)
        obs=torch.from_numpy(sensed()[None]);history=obs[:,None].repeat(1,50,1)
        for _ in range(5):action=policy(obs,history)
        self.assertEqual(policy.last_decision.phase,'ARRIVED')
        self.assertIsNone(dribbler.seen)
        torch.testing.assert_close(action,torch.full((1,22),.2))

    def test_handoff_requires_nearby_stable_ball_observation(self):
        far=MotionTactics()
        for t in (0.,.02,.04):d=far.update(sensed(ball=(3.,0.)),t)
        self.assertEqual(d.phase,'APPROACH');self.assertFalse(far.arrived)
        moving=MotionTactics()
        for t in (0.,.02):moving.update(sensed(),t)
        d=moving.update(sensed(robot=(.06,0.)),.04)
        self.assertEqual(d.phase,'APPROACH');self.assertFalse(moving.arrived)
        stopped=MotionTactics()
        for t in (0.,.02,.04):d=stopped.update(sensed(),t)
        self.assertEqual(d.phase,'DRIBBLE')

    def test_edge_search_keeps_turning_toward_the_field(self):
        tactics=MotionTactics();obs=sensed(robot=(5.8,1.79),yaw=-1.6,visible=False)
        d=tactics.update(obs,0.)
        self.assertLess(wrap(d.desired_heading-tactics.yaw),0.)
        self.assertLessEqual(d.braking,.35)

    def test_navigation_and_full_task_scores_cannot_be_paired(self):
        full=dict(config=dict(stage='full'));nav=dict(config=dict(stage='navigate'))
        with patch('q1_task.report.read',side_effect=[(full,[]),(nav,[])]):
            with self.assertRaisesRegex(ValueError,'stage'):compare([Path('a'),Path('b')])


if __name__=='__main__':unittest.main()
