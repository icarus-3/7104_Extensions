"""Actual MuJoCo drill with random ball/robot poses and a single-attacker referee."""
import math
from pathlib import Path
import numpy as np
import mujoco
from q1_demo.config import ROOT
from q1_train.environment import SoccerEnv
from .rules import Field, Referee, make_rules_model
from .tactics import shot_quality
from .shot_audit import confirmed_kick,qualifying_final_shot


def sample_layout(seed,cohort='uniform'):
    rng=np.random.default_rng(seed)
    for _ in range(1000):
        robot=rng.uniform([-6.2,-3.7],[6.2,3.7])
        ball=rng.uniform([-6.1,-3.8],[6.1,3.8])
        yaw=float(rng.uniform(-math.pi,math.pi))
        if cohort=='behind':
            angle=math.atan2(ball[1]-robot[1],ball[0]-robot[0]);yaw=angle+math.pi
        elif cohort=='sideline':ball[1]=rng.choice([-1.,1.])*rng.uniform(3.7,4.2)
        elif cohort=='corner':ball=[rng.choice([-1.,1.])*rng.uniform(5.8,6.5),rng.choice([-1.,1.])*rng.uniform(3.6,4.1)]
        elif cohort=='dribble':
            robot=np.array([-2.,rng.uniform(-1.5,1.5)])
            yaw=0.;ball=robot+[rng.uniform(.7,1.),rng.uniform(-.1,.1)]
        if np.linalg.norm(np.asarray(ball)-robot)>=.65:
            return dict(robot_xy=np.asarray(robot).tolist(),ball_xy=np.asarray(ball).tolist(),yaw=yaw,cohort=cohort)
    raise RuntimeError('Unable to sample collision-free layout')


class MatchEnv:
    def __init__(self,seed,cohort='uniform',seconds=60):
        self.base=SoccerEnv(seed,'front',seconds=seconds,jitter=False)
        self.player=self.base.player;p=self.player
        old=p.model
        p.model=make_rules_model(ROOT/'vendor/expert/resources/q1_description/q1_soccer.xml')
        assert (p.model.nq,p.model.nv,p.model.nu)==(old.nq,old.nv,old.nu)
        assert np.array_equal(p.model.jnt_qposadr,old.jnt_qposadr)
        p.data=mujoco.MjData(p.model)
        feet={p.model.body(n).id for n in p.cfg['asset']['foot_names']}
        self.base.foot_geoms={i for i in range(p.model.ngeom) if p.model.geom_bodyid[i] in feet and p.model.geom_contype[i]}
        self.base.ball_geom=p.model.geom('soccer_ball').id
        self.referee=Referee(p.model,p.data)
        self.seconds=seconds;self.cohort=cohort
        self.reset(seed)

    def reset(self,seed,layout=None):
        p=self.player;self.seed=seed;self.layout=sample_layout(seed,self.cohort) if layout is None else layout
        if np.linalg.norm(np.asarray(self.layout['robot_xy'])-self.layout['ball_xy'])<.65:
            raise ValueError('Robot/ball reset overlap')
        if not (abs(self.layout['ball_xy'][0])<6.9 and abs(self.layout['ball_xy'][1])<4.4):
            raise ValueError('Ball reset must be inside playable field')
        self.base.reset()
        mujoco.mj_resetData(p.model,p.data)
        yaw=self.layout['yaw']
        p.data.qpos[p.root_addr:p.root_addr+7]=[*self.layout['robot_xy'],p.cfg['init_state']['pos'][2],math.cos(yaw/2),0,0,math.sin(yaw/2)]
        p.data.qpos[p.pos_addrs]=p.default_pos
        p.data.qpos[p.ball_addr:p.ball_addr+7]=[*self.layout['ball_xy'],.11,1,0,0,0]
        p.data.qvel[:]=0;p.data.ctrl[:]=0;p.actions[:]=0;p.targets[:]=p.default_pos
        ball_velocity=np.asarray(self.layout.get('ball_velocity_xy',[0.,0.]),dtype=float)
        if ball_velocity.shape!=(2,) or not np.isfinite(ball_velocity).all():
            raise ValueError('Initial ball velocity must be a finite XY vector')
        p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]=ball_velocity
        radius=p.model.geom_size[self.base.ball_geom,0]
        p.data.qvel[p.ball_vel_addr+3:p.ball_vel_addr+5]=[-ball_velocity[1]/radius,ball_velocity[0]/radius]
        p.history[:]=0;p.ball_history[:]=0
        p.physics_steps=p.control_steps=p.total_steps=p.goal_hold_steps=0
        mujoco.mj_forward(p.model,p.data)
        self.referee.reset(p.data.qpos[p.ball_addr:p.ball_addr+3])
        self.first_touch=None;self.touch_events=0;self.touching=False;self.last_contact_time=-1.
        self.dribble_m=0.;self.controlled_seconds=0.;self.controlled_anchor=None;self.min_distance=self.base.ball_distance()
        self.initial_quality=shot_quality(self.layout['ball_xy']);self.best_quality=self.initial_quality
        self.shot_requests=[];self.physical_releases=[]
        self.contact_segment=None;self.foot_contact_events=[]
        self.previous_ball_velocity=ball_velocity.copy()
        self.previous_ball=p.data.qpos[p.ball_addr:p.ball_addr+2].copy()
        self.pending_end=None
        obs=p.prepare_observation()
        return obs

    def on_physics(self):
        p=self.player
        if self.referee.event:return
        ball=p.data.qpos[p.ball_addr:p.ball_addr+3]
        self.referee.update(p.data,ball)
        if self.referee.event:return
        touching=False;impulse=0.
        for contact_id,c in enumerate(p.data.contact):
            if c.dist>0 or c.efc_address<0 or self.base.ball_geom not in c.geom:continue
            partner=int(c.geom[0] if c.geom[1]==self.base.ball_geom else c.geom[1])
            if partner in self.base.foot_geoms:
                touching=True
                force=np.zeros(6,dtype=float)
                mujoco.mj_contactForce(p.model,p.data,contact_id,force)
                impulse+=float(np.linalg.norm(force[:3]))*p.model.opt.timestep
        if touching:
            if not self.touching:
                self.contact_segment=dict(contact_start_s=float(p.data.time),
                    contact_start_ball_xy_m=ball[:2].tolist(),
                    contact_start_quality=shot_quality(ball[:2]),foot_impulse_ns=0.,
                    ball_velocity_before_contact=self.previous_ball_velocity.copy(),
                    controlled_displacement_before_contact_m=self.dribble_m,
                    controlled_seconds_before_contact=self.controlled_seconds,
                    touches_before_contact=self.touch_events)
                self.foot_contact_events.append(dict(time_s=float(p.data.time),event='FOOT_CONTACT'))
            self.contact_segment['foot_impulse_ns']+=impulse
            if self.first_touch is None:self.first_touch=float(p.data.time)
            if not self.touching and p.data.time-self.last_contact_time>.08:self.touch_events+=1
            self.last_contact_time=float(p.data.time)
        distance=self.base.ball_distance();self.min_distance=min(self.min_distance,distance)
        speed=np.linalg.norm(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2])
        if self.touching and not touching and self.contact_segment is not None:
            direction=np.array([7.,0.])-ball[:2]
            direction/=max(np.linalg.norm(direction),1e-9)
            segment=self.contact_segment
            before_velocity=segment.pop('ball_velocity_before_contact')
            velocity=p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+3]
            goal_plane=self.referee.field.half_length+self.referee.field.ball_radius
            projected_y=None
            if velocity[0]>.05 and ball[0]<goal_plane:
                projected_y=float(ball[1]+velocity[1]*(goal_plane-ball[0])/velocity[0])
            release=dict(time_s=float(p.data.time),
                ball_position_m=ball.tolist(),ball_velocity_m_s=velocity.tolist(),
                ball_velocity_before_contact_m_s=before_velocity.tolist(),
                straight_line_y_at_goal_plane_m=projected_y,
                geometric_quality=shot_quality(ball[:2]),
                goalward_speed=float(direction@velocity[:2]),
                goalward_speed_gain=float(direction@(velocity[:2]-before_velocity)),
                controlled_displacement_m=self.dribble_m,controlled_seconds=self.controlled_seconds,
                distinct_touch_events=self.touch_events,**segment)
            release['kick_confirmed']=confirmed_kick(release)
            self.physical_releases.append(release)
            self.contact_segment=None
        self.touching=touching
        q=p.data.qpos[p.root_addr+3:p.root_addr+7]
        upright=1-2*(q[1]**2+q[2]**2)>.65
        controlled=self.first_touch is not None and distance<.8 and speed<1.5 and upright
        if controlled:
            if self.controlled_anchor is None:self.controlled_anchor=ball[:2].copy()
            self.dribble_m=max(self.dribble_m,float(np.linalg.norm(ball[:2]-self.controlled_anchor)))
            self.controlled_seconds+=float(p.model.opt.timestep)
        else:self.controlled_anchor=None
        self.previous_ball=ball[:2].copy()
        self.previous_ball_velocity=p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2].copy()
        self.best_quality=max(self.best_quality,shot_quality(ball[:2]))

    def step(self,raw_action):
        p=self.player
        if self.pending_end:return self.terminal_observation.copy(),self.pending_end
        self.base.action_source.action=np.asarray(raw_action,dtype=np.float32)
        for _ in range(p.decimation):
            p.step(auto_reset=False,on_physics=self.on_physics)
            if self.referee.event:break
        v=p.model.jnt_dofadr[p.root_joint]
        finite=np.isfinite(p.data.qpos).all() and np.isfinite(p.data.qvel).all()
        fall=not finite or p.data.qpos[p.root_addr+2]<p.cfg['rewards']['terminate_height'] or np.square(p.data.qvel[v:v+6]).sum()>p.cfg['rewards']['terminate_vel']
        event=self.referee.event
        cause=event or ('fall' if fall else ('collector_limit' if p.data.time>=self.seconds else None))
        obs=p.prepare_observation() if finite else np.zeros(79,dtype=np.float32)
        if cause:
            self.pending_end=cause;self.terminal_observation=obs.copy()
        return obs,cause

    def outcome(self,policy):
        t=float(self.player.data.time)
        tactical=getattr(policy,'tactics',None)
        phases=tactical.transitions if tactical else []
        requested_shot=any(e['phase']=='SHOOT' for e in phases)
        legal_goal=self.referee.event=='goal'
        real_touch=self.first_touch is not None
        controlled=self.dribble_m>=1. and self.controlled_seconds>=.5 and self.touch_events>=2
        release=self.physical_releases[-1] if self.physical_releases else None
        shot_quality_actual=release.get('contact_start_quality',release['geometric_quality']) if release else 0.
        improved=shot_quality_actual>=self.initial_quality+.1
        dribble_required=self.initial_quality<.38
        physical_shot=bool(release and release['goalward_speed']>.2)
        final_shot=qualifying_final_shot(release,self.initial_quality,dribble_required)
        sequence=legal_goal and real_touch and final_shot
        kicks=[r for r in self.physical_releases if confirmed_kick(r)]
        return dict(legal_goal=legal_goal,real_foot_contact=real_touch,
                    controlled_dribble=controlled,controlled_dribble_m=self.dribble_m,
                    controlled_seconds=self.controlled_seconds,distinct_touch_events=self.touch_events,
                    initial_geometric_quality=self.initial_quality,best_geometric_quality=self.best_quality,
                    geometric_quality_improved=improved,shot_requested=requested_shot,
                    shot_request_audit=self.shot_requests,dribble_required=dribble_required,
                    physical_release_audit=self.physical_releases,physical_shot=physical_shot,
                    foot_contact_events=self.foot_contact_events,
                    confirmed_kicks=len(kicks),final_shot_executed=final_shot,
                    last_foot_contact_s=self.last_contact_time if self.first_touch is not None else None,
                    last_confirmed_kick_s=kicks[-1]['time_s'] if kicks else None,
                    goal_without_qualifying_final_shot=legal_goal and not final_shot,
                    goal_seconds_after_last_contact=t-self.last_contact_time if legal_goal and self.first_touch is not None else None,
                    sequence_success=sequence,referee_event=self.referee.event,
                    referee_events=self.referee.events,duration_s=t,phases=phases,
                    dribble_metrics_are_task_criteria_not_football_laws=True)

    def audit_shot_request(self):
        p=self.player
        self.shot_requests.append(dict(time_s=float(p.data.time),
            geometric_quality=shot_quality(p.data.qpos[p.ball_addr:p.ball_addr+2]),
            controlled_displacement_m=self.dribble_m))
