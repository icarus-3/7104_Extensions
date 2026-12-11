from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from train_motion_il import FORMAT as V1_FORMAT, TrackingPolicy as V1Policy
from train_motion_il_v2 import TrackingPolicy as V2Policy, MotionEnv, digest, load_warm_start

MOTION=ROOT/'shared/supermimic/expert/resources/motions/q1/male1_side_step_left.csv'


def test_zero_added_weights_preserve_actor_and_critic(tmp_path):
    # Exercise the production conversion without archived training checkpoints.
    old = V1Policy()
    new = V2Policy()
    expert = ROOT / 'shared/supermimic/expert'
    checkpoint = tmp_path / 'warm-start.pt'
    torch.save(dict(
        format=V1_FORMAT,
        config=dict(
            motion_sha256=digest(MOTION),
            residual_scale=.25,
            runtime_sha256=digest(expert / 'runtime.py'),
            config_sha256=digest(expert / 'configs/Q1.yaml'),
            scene_sha256=digest(expert / 'resources/q1_description/q1_soccer.xml'),
        ),
        policy=old.state_dict(),
    ), checkpoint)
    load_warm_start(new, checkpoint, MOTION, .25)
    obs=torch.randn(8,102)
    with torch.no_grad():
        a,v=old(obs[:,:100]);b,w=new(obs)
    torch.testing.assert_close(a.mean,b.mean,atol=0,rtol=0)
    torch.testing.assert_close(a.stddev,b.stddev,atol=0,rtol=0)
    torch.testing.assert_close(v,w,atol=0,rtol=0)
    assert torch.count_nonzero(new.actor[0].weight[:,100:])==0
    assert torch.count_nonzero(new.critic[0].weight[:,100:])==0


def test_feedback_control_only_changes_last_two_inputs():
    on=MotionEnv(MOTION,42,random_start=False,jitter=0,position_feedback=True)
    off=MotionEnv(MOTION,42,random_start=False,jitter=0,position_feedback=False)
    on.sim.data.qpos[on.sim.root_addr]+=.03
    off.sim.data.qpos[off.sim.root_addr]+=.03
    a,b=on.observe(),off.observe()
    np.testing.assert_array_equal(a[:100],b[:100])
    assert np.linalg.norm(a[-2:])>0
    np.testing.assert_array_equal(b[-2:],np.zeros(2))
    x=on.step(np.zeros(22));y=off.step(np.zeros(22))
    assert x[1:3]==y[1:3]
    np.testing.assert_array_equal(on.sim.data.qpos,off.sim.data.qpos)
