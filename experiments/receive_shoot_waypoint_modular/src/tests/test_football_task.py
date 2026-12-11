"""Rules geometry, observation isolation, controlled-dribble task accounting."""
import unittest
import numpy as np
from q1_task.rules import boundary_crossing,Field,Referee,make_rules_model
from q1_task.tactics import Tactics,shot_quality,shooting_position
from q1_task.environment import sample_layout,MatchEnv
from q1_demo.config import ROOT


class FootballTaskTests(unittest.TestCase):
    def test_near_ball_memory_is_bounded_and_ignores_hidden_coordinates(self):
        obs=np.zeros(79);obs[6]=.8;obs[8]=1.;obs[9]=7.;obs[11]=1.
        normal=Tactics();extended=Tactics(near_ball_memory_seconds=3.)
        self.assertEqual(normal.update(obs,0).phase,'DRIBBLE')
        self.assertEqual(extended.update(obs,0).phase,'DRIBBLE')
        hidden=obs.copy();hidden[8]=0;hidden[6:8]=1000.
        self.assertEqual(normal.update(hidden,1.1).phase,'SEARCH')
        d=extended.update(hidden,1.1)
        self.assertEqual(d.phase,'DRIBBLE')
        np.testing.assert_allclose(d.estimated_ball,[.8,0.])
        self.assertEqual(extended.update(hidden,3.1).phase,'SEARCH')

    def test_dribble_pacing_prefers_ball_speed_robot_can_follow(self):
        from q1_task.training import pace_reward
        self.assertGreater(pace_reward(.23,0.,.13,.25),pace_reward(.6,0.,.13,.25))
        self.assertGreater(pace_reward(.23,0.,.13,.25),pace_reward(0.,0.,.13,.25))
    def test_ball_center_crossing_is_not_whole_ball_out(self):
        self.assertIsNone(boundary_crossing([6.9,0,.1],[7.05,0,.1]))
        self.assertEqual(boundary_crossing([7.05,0,.1],[7.15,0,.1])[1],'goal')

    def test_high_ball_is_not_a_goal_and_first_boundary_wins(self):
        self.assertEqual(boundary_crossing([6.9,0,1.2],[7.2,0,1.2])[1],'goal_kick')
        self.assertEqual(boundary_crossing([6.9,4.4,.1],[7.2,4.8,.1])[1],'throw_in')

    def test_own_goal_distinct_and_goal_must_clear_post(self):
        self.assertEqual(boundary_crossing([-6.9,0,.1],[-7.2,0,.1])[1],'own_goal')
        self.assertEqual(boundary_crossing([6.9,1.25,.1],[7.2,1.25,.1])[1],'goal_kick')

    def test_invisible_ball_coordinates_do_not_affect_search(self):
        a=np.zeros(79);a[9:11]=[9.,0.];a[11]=1
        b=a.copy();b[6:8]=[-1000,1000]
        first,second=Tactics().update(a,0),Tactics().update(b,0)
        self.assertIsNone(first.estimated_ball);self.assertIsNone(second.estimated_ball)
        np.testing.assert_array_equal(first.waypoint,second.waypoint)
        self.assertEqual(first.phase,'SEARCH')

    def test_geometric_quality_is_better_near_center_and_waypoint_in_field(self):
        self.assertGreater(shot_quality([4.,0.]),shot_quality([-4.,3.]))
        point=shooting_position([-5.,3.5]);self.assertLess(abs(point[1]),1.5)
        self.assertLess(point[0],7.)

    def test_random_poses_remain_playable_and_collision_free(self):
        for cohort in ['uniform','behind','sideline','corner','dribble']:
            for seed in range(50):
                d=sample_layout(seed,cohort)
                self.assertGreaterEqual(np.linalg.norm(np.asarray(d['robot_xy'])-d['ball_xy']),.65)
                self.assertLess(abs(d['ball_xy'][0]),6.9);self.assertLess(abs(d['ball_xy'][1]),4.4)

    def test_collision_crossbar_and_arm_mapping(self):
        model=make_rules_model(ROOT/'vendor/expert/resources/q1_description/q1_soccer.xml')
        self.assertGreater(model.geom('rules_crossbar_1').contype,0)
        import mujoco
        data=mujoco.MjData(model);ref=Referee(model,data)
        names=[model.body(model.geom_bodyid[g]).name for g in ref.arm_geoms]
        self.assertTrue(any('elbow' in n for n in names))
        self.assertFalse(any('shoulder_roll' in n or 'shoulder_pitch' in n for n in names))

    def test_rule_event_is_latched_after_first_crossing(self):
        import mujoco
        model=make_rules_model(ROOT/'vendor/expert/resources/q1_description/q1_soccer.xml')
        data=mujoco.MjData(model);ref=Referee(model,data);ref.reset([0,4.4,.1])
        self.assertEqual(ref.update(data,[0,4.7,.1]),'throw_in')
        self.assertEqual(ref.update(data,[7.2,0,.1]),'throw_in')

    def test_high_ball_physically_hits_added_crossbar(self):
        import mujoco
        model=make_rules_model(ROOT/'vendor/expert/resources/q1_description/q1_soccer.xml')
        data=mujoco.MjData(model)
        free=np.flatnonzero(model.jnt_type==mujoco.mjtJoint.mjJNT_FREE)[-1]
        pos=model.jnt_qposadr[free];vel=model.jnt_dofadr[free]
        data.qpos[pos:pos+7]=[6.82,0.,1.025,1.,0.,0.,0.]
        data.qvel[vel:vel+3]=[3.,0.,0.]
        mujoco.mj_forward(model,data)
        bar=model.geom('rules_crossbar_1').id;hit=False;furthest=6.82
        for _ in range(100):
            mujoco.mj_step(model,data)
            hit|=any(bar in c.geom and c.dist<=0 for c in data.contact)
            furthest=max(furthest,float(data.qpos[pos]))
        self.assertTrue(hit);self.assertLess(furthest,7.1)

    def test_direct_goal_without_dribble_cannot_pass_sequence(self):
        env=MatchEnv(920021,'dribble',seconds=1)
        env.referee.event='goal';env.first_touch=.1
        class Dummy:
            class tactics:
                transitions=[dict(phase='SHOOT')]
        result=env.outcome(Dummy())
        self.assertTrue(result['legal_goal']);self.assertFalse(result['sequence_success'])

    def test_sequence_audit_does_not_depend_on_controller_phase_labels(self):
        env=MatchEnv(920021,'dribble',seconds=1)
        env.referee.event='goal';env.first_touch=.1
        env.dribble_m=1.2;env.controlled_seconds=1.;env.touch_events=3
        env.physical_releases=[dict(time_s=2.,geometric_quality=.5,goalward_speed=1.,
            controlled_displacement_m=1.2,controlled_seconds=1.,distinct_touch_events=3,
            foot_impulse_ns=.1,goalward_speed_gain=.5,contact_start_quality=.5,
            controlled_displacement_before_contact_m=1.2,controlled_seconds_before_contact=1.,touches_before_contact=3)]
        self.assertTrue(env.outcome(object())['sequence_success'])

    def test_dribbling_after_shot_does_not_retroactively_validate_shot(self):
        env=MatchEnv(920021,'dribble',seconds=1)
        env.referee.event='goal';env.first_touch=.1
        env.dribble_m=2.;env.controlled_seconds=2.;env.touch_events=4
        env.physical_releases=[dict(time_s=2.,geometric_quality=.5,goalward_speed=1.,
            controlled_displacement_m=.1,controlled_seconds=.1,distinct_touch_events=1,
            foot_impulse_ns=.1,goalward_speed_gain=.5,contact_start_quality=.5,
            controlled_displacement_before_contact_m=.1,controlled_seconds_before_contact=.1,touches_before_contact=1)]
        self.assertFalse(env.outcome(object())['sequence_success'])

    def test_ended_drill_does_not_continue_physics(self):
        env=MatchEnv(920021,'dribble',seconds=.02)
        _,cause=env.step(np.zeros(22,dtype=np.float32))
        self.assertEqual(cause,'collector_limit')
        before=env.player.data.qpos.copy();time_before=float(env.player.data.time)
        _,again=env.step(np.ones(22,dtype=np.float32))
        self.assertEqual(again,cause)
        self.assertEqual(float(env.player.data.time),time_before)
        np.testing.assert_array_equal(before,env.player.data.qpos)

    def test_good_ball_position_does_not_request_unreachable_shot(self):
        obs=np.zeros(79);obs[8]=1.;obs[6:8]=[4.,0.];obs[9:11]=[7.,0.];obs[11]=1.
        self.assertEqual(Tactics(shot_gate='legacy').update(obs,0).phase,'SHOOT')
        decision=Tactics().update(obs,0)
        self.assertNotEqual(decision.phase,'SHOOT')
        self.assertEqual(decision.shot_block_reason,'BALL_OUT_OF_REACH')

    def test_shot_request_needs_recent_ball_and_aligned_body(self):
        obs=np.zeros(79);obs[8]=1.;obs[6:8]=[.4,0.];obs[9:11]=[3.4,0.];obs[11]=1.
        tactics=Tactics();self.assertEqual(tactics.update(obs,0).phase,'SHOOT')
        obs[8]=0;self.assertEqual(tactics.update(obs,.3).shot_block_reason,'STALE_BALL_OBSERVATION')
        obs[8]=1;obs[6]=-.4;obs[9]=-3.4;obs[11]=-1.
        self.assertEqual(Tactics().update(obs,0).shot_block_reason,'ROBOT_NOT_ALIGNED')

    def test_rolling_ball_without_new_contact_is_not_a_confirmed_kick(self):
        from q1_task.shot_audit import confirmed_kick
        self.assertFalse(confirmed_kick(dict(goalward_speed=.6,goalward_speed_gain=0.,foot_impulse_ns=0.)))
        self.assertFalse(confirmed_kick(dict(goalward_speed=.6,goalward_speed_gain=0.,foot_impulse_ns=.1)))
        self.assertTrue(confirmed_kick(dict(goalward_speed=.6,goalward_speed_gain=.3,foot_impulse_ns=.1)))

    def test_late_shot_requests_do_not_relabel_earlier_touch_as_final_shot(self):
        env=MatchEnv(920021,'dribble',seconds=30)
        env.referee.event='goal';env.first_touch=4.;env.last_contact_time=7.75;env.player.data.time=26.08
        env.dribble_m=1.4;env.controlled_seconds=8.;env.touch_events=2
        env.physical_releases=[dict(time_s=7.75,geometric_quality=.12,goalward_speed=.6,
            controlled_displacement_m=.65,controlled_seconds=3.,distinct_touch_events=2,
            foot_impulse_ns=.1,goalward_speed_gain=.3,contact_start_quality=.12,
            controlled_displacement_before_contact_m=.6,controlled_seconds_before_contact=3.,touches_before_contact=1)]
        env.shot_requests=[dict(time_s=14.,geometric_quality=.4)]
        result=env.outcome(object())
        self.assertTrue(result['legal_goal']);self.assertFalse(result['final_shot_executed'])
        self.assertTrue(result['goal_without_qualifying_final_shot']);self.assertFalse(result['sequence_success'])


if __name__=='__main__':unittest.main()
