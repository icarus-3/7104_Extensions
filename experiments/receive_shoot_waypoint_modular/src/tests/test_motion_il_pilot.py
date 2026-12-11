"""Control and rollout boundary checks for the standalone IL pilot."""
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from train_motion_il import gae,MotionEnv,TrackingPolicy,evaluate
from screen_motion_tracking import screen

MOTION=ROOT/'shared/supermimic/expert/resources/motions/q1/male1_side_step_left.csv'


def test_terminal_gae_does_not_cross_reset_and_rollout_edge_bootstraps():
    adv,ret=gae(torch.tensor([[1.],[2.]]),torch.tensor([[10.],[20.]]),
                torch.tensor([[True],[False]]),torch.tensor([30.]),gamma=.9,lam=.8)
    torch.testing.assert_close(adv,torch.tensor([[-9.],[9.]]))
    torch.testing.assert_close(ret,torch.tensor([[1.],[29.]]))


def test_zero_feedback_exactly_reproduces_pd_and_requires_reset():
    baseline=screen(MOTION,.01)
    env=MotionEnv(MOTION,42,random_start=False,jitter=0)
    assert env.observe().shape==(100,)
    while True:
        _,_,done,info=env.step(np.zeros(22))
        assert np.all(np.abs(env.sim.data.ctrl)<=env.sim.effort_limits)
        if done:break
    assert info['result']==baseline['result']
    assert info['duration_s']==baseline['simulated_seconds']
    assert info['joint_rmse_rad']==pytest.approx(baseline['joint_rmse_rad'],abs=1e-12)
    with pytest.raises(RuntimeError):env.step(np.zeros(22))
    env.reset()
    env.step(np.zeros(22))


def test_evaluation_does_not_change_training_torch_rng():
    torch.set_num_threads(2)
    policy=TrackingPolicy()
    before=torch.get_rng_state().clone()
    report=evaluate(policy,MOTION,[920001],torch.device('cpu'),.25,.005)
    assert torch.equal(before,torch.get_rng_state())
    assert report['episodes'][0]['start_frame']==0
