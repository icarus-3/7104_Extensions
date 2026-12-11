"""Commanded motion keeps sensor feedback and cannot pass by standing still."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from q1_task.locomotion import MovementPolicy,motion_result


class EchoActor(torch.nn.Module):
    def forward(self,obs,history):
        self.seen=obs.clone(),history.clone()
        return torch.zeros((1,22))


class LocomotionTests(unittest.TestCase):
    def test_heading_feedback_corrects_drift_and_keeps_proprioception(self):
        actor=EchoActor();policy=MovementPolicy(actor)
        obs=torch.zeros((1,79));obs[0,11]=1.;obs[0,13:]=torch.arange(66)
        history=obs[:,None].repeat(1,50,1)
        policy(obs,history)
        drift=obs.clone();drift[0,11:13]=torch.tensor([np.cos(-.2),np.sin(-.2)])
        policy(drift,history)
        command,causal=actor.seen
        self.assertGreater(policy.current_angle,0.)
        self.assertGreater(float(command[0,7]),0.)
        torch.testing.assert_close(command[:,13:],drift[:,13:])
        torch.testing.assert_close(causal[0,0],command[0])
        torch.testing.assert_close(drift[:,6:9],torch.zeros((1,3)))

    def test_motion_command_is_independent_of_actual_ball_measurement(self):
        a,b=EchoActor(),EchoActor()
        one=MovementPolicy(a);two=MovementPolicy(b)
        obs=torch.zeros((1,79));obs[0,11]=1.
        changed=obs.clone();changed[0,6:9]=torch.tensor([-100.,100.,1.])
        history=obs[:,None].repeat(1,50,1)
        one(obs,history);two(changed,history)
        torch.testing.assert_close(a.seen[0],b.seen[0])
        torch.testing.assert_close(a.seen[1],b.seen[1])

    def rows(self):
        return np.array([[.02,0.,0.,.4,0.,0.,0.,0.,0.,0.,1.],
            [8.,3.,0.,.4,0.,.5,0.,0.,0.,0.,1.]])

    def test_movement_label_does_not_make_stationary_robot_pass(self):
        audit=SimpleNamespace(steps=np.array([0,0]),bad_time=0.,bad_bodies=set(),env=None)
        rows=self.rows();rows[:,1:3]=0.
        self.assertFalse(motion_result(rows,'forward','collector_limit',8.,audit)['movement_passed'])

    def test_crawling_or_nonfoot_ground_support_cannot_pass_walking(self):
        audit=SimpleNamespace(steps=np.array([4,4]),bad_time=0.,bad_bodies=set(),env=None)
        self.assertTrue(motion_result(self.rows(),'forward','collector_limit',8.,audit)['movement_passed'])
        audit.bad_time=.04
        self.assertFalse(motion_result(self.rows(),'forward','collector_limit',8.,audit)['movement_passed'])


if __name__=='__main__':unittest.main()
