"""Dribbling starts on real sensed arrivals and cannot inherit carry credit."""
import json,unittest
import numpy as np
from q1_task.dribble import DribbleCommand,DribbleAudit,ArrivalDribbleEnv,blend_handoff
from q1_task.environment import MatchEnv
from q1_task.shot_states import capture


class ArrivalDribbleTests(unittest.TestCase):
    def frame(self):
        env=MatchEnv(3600001,'dribble',seconds=4.)
        cmd=DribbleCommand();obs=env.player.prepared_observation.copy();history=np.repeat(obs[None],50,0)
        cmd.update(obs,0.)
        for _ in range(20):
            obs,cause=env.step(np.zeros(22,dtype=np.float32));self.assertIsNone(cause)
            history=np.concatenate((obs[None],history[:-1]),0);cmd.update(obs,float(env.player.data.time))
        self.assertIsNotNone(cmd.observer.point)
        frame=capture(env,obs,history,3600001)
        frame.update(carry_history=cmd.history.copy(),carry_state=np.str_(json.dumps(cmd.snapshot(float(env.player.data.time)))))
        return env,frame

    def test_hidden_ball_coordinates_never_authorize_handoff(self):
        cmd=DribbleCommand();obs=np.zeros(79,dtype=np.float32);obs[2]=-1.;obs[9]=7.;obs[11]=1.
        for i in range(100):
            obs[6:8]=[1000.,-1000.];cmd.update(obs,i*.02)
        self.assertFalse(cmd.ready(2.));self.assertIsNone(cmd.observer.point)
        np.testing.assert_array_equal(cmd.history[0,6:9],obs[6:9])

    def test_handoff_blends_from_executed_action_without_scaling_pose_to_zero(self):
        old=np.linspace(-.2,.2,22);new=np.linspace(.3,-.3,22)
        np.testing.assert_allclose(blend_handoff(new,old,0.),old)
        np.testing.assert_allclose(blend_handoff(new,old,.15),(old+new)/2)
        np.testing.assert_allclose(blend_handoff(new,old,.3),new)

    def test_saved_commands_and_raw_sensor_history_stay_distinct_after_reset(self):
        original,frame=self.frame();env=ArrivalDribbleEnv(3600002,[frame],seconds=4.)
        command,_,history=env.reset(0)
        np.testing.assert_array_equal(command,frame['carry_history'][0])
        np.testing.assert_array_equal(history,frame['carry_history'])
        np.testing.assert_array_equal(env.env.player.prepared_observation,frame['observations'])
        action=np.linspace(-.03,.03,22,dtype=np.float32)
        obs1,cause1=original.step(frame['actions'])
        env.step(action)  # Blend at t=0 executes exactly the saved action.
        self.assertIsNone(cause1)
        np.testing.assert_allclose(env.env.player.data.qpos,original.player.data.qpos,atol=1e-11,rtol=0)
        np.testing.assert_allclose(env.env.player.prepared_observation,obs1,atol=1e-7,rtol=0)

    def test_ball_motion_and_prior_contact_cannot_pass_a_new_carry_drill(self):
        env=MatchEnv(3600003,'dribble',seconds=4.);audit=DribbleAudit(env);audit.start([5.,0.])
        env.dribble_m=3.;env.touch_events=9;env.controlled_seconds=5.
        self.assertFalse(audit.metrics()['dribble_stage_success'])
        self.assertEqual(audit.metrics()['carry_new_touches'],0)
        audit.metres=2.;audit.seconds=3.;audit.touches=3;audit.max_tilt=0.;audit.min_height=.4
        env.referee.event='throw_in'
        self.assertFalse(audit.metrics()['dribble_stage_success'])

    def test_audit_requires_slow_controlled_progress_and_new_touches_together(self):
        env=MatchEnv(3600004,'dribble',seconds=4.);p=env.player
        audit=DribbleAudit(env);audit.start([5.,0.])
        p.data.qpos[p.ball_addr]+=1.1
        p.data.qpos[p.root_addr:p.root_addr+2]=p.data.qpos[p.ball_addr:p.ball_addr+2]-[.55,0.]
        audit.metres=1.1;audit.seconds=2.1;audit.touches=2;audit.max_tilt=8.;audit.min_height=.4
        p.data.qvel[p.ball_vel_addr]=.3
        self.assertTrue(audit.metrics()['dribble_stage_success'])
        p.data.qvel[p.ball_vel_addr]=1.4
        self.assertFalse(audit.metrics()['dribble_stage_success'])
        p.data.qvel[p.ball_vel_addr]=.3;audit.touches=1
        self.assertFalse(audit.metrics()['dribble_stage_success'])
        audit.touches=2;env.referee.event='throw_in'
        self.assertFalse(audit.metrics()['dribble_stage_success'])


if __name__=='__main__':unittest.main()
