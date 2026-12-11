"""Connect sensor-based ball search to the verified command-driven walking actor."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from .locomotion import MovementPolicy
from .tactics import Tactics,TacticalPolicy,Decision,shot_quality


def wrap(angle):return math.atan2(math.sin(angle),math.cos(angle))


@dataclass
class MotionDecision(Decision):
    desired_heading:float=0.
    braking:float=0.


class SensedBall:
    """Only observed coordinates enter memory; command targets never enter it."""
    def __init__(self):
        self.point=None;self.candidate=None;self.streak=0;self.last_seen=-float('inf')

    def update(self,obs,robot,yaw,time_s):
        if obs[8]>.5:
            c,s=math.cos(yaw),math.sin(yaw)
            measured=robot+np.array([[c,-s],[s,c]])@np.asarray(obs[6:8])
            if not np.isfinite(measured).all() or abs(measured[0])>7.5 or abs(measured[1])>5.:
                self.streak=0;return
            self.streak+=1
            if self.candidate is None or time_s-self.last_seen>2. and self.streak==1:self.candidate=measured.copy()
            else:self.candidate=.85*self.candidate+.15*measured
            if self.streak>=3:
                self.point=self.candidate.copy();self.last_seen=float(time_s)
        else:self.streak=0


class MotionTactics(Tactics):
    def __init__(self,atlas=None,navigation_only=False):
        super().__init__(atlas)
        self.navigation_only=navigation_only;self.arrived=False
        self.observer=SensedBall();self.previous_robot=None;self.previous_time=None
        self.speed=0.;self.search_direction=1.;self.scan_progress=0.;self.previous_yaw=None
        self.search_started=0.;self.search_origin=None;self.grid_index=0
        self.grid=[np.array(p,dtype=float) for p in [(0,0),(-3,2),(3,2),(3,-2),(-3,-2)]]

    def turn_side(self):
        # Known field/post geometry and self-localization only. Prefer an arc
        # with room for the robot when starting near either goal frame.
        posts=np.array([[x,y] for x in (-7.,7.) for y in (-1.425,1.425)])
        scores=[]
        for sign in (1.,-1.):
            times=np.linspace(0,4.,25);w=sign*.3;v=.18
            points=self.robot+np.column_stack([v/w*(np.sin(self.yaw+w*times)-math.sin(self.yaw)),
                -v/w*(np.cos(self.yaw+w*times)-math.cos(self.yaw))])
            clearance=float(np.linalg.norm(points[:,None]-posts[None],axis=2).min())
            scores.append(clearance)
        return 1. if scores[0]>=scores[1] else -1.

    def search(self,time_s):
        if self.phase!='SEARCH' or self.search_origin is None:
            self.search_started=time_s;self.search_origin=self.robot.copy();self.scan_progress=0.
            self.search_direction=self.turn_side()
        if self.previous_yaw is not None:
            self.scan_progress=max(0.,self.scan_progress+self.search_direction*wrap(self.yaw-self.previous_yaw))
        edge=abs(self.robot[0])>4.5 or abs(self.robot[1])>3.
        if edge or self.scan_progress>=2*math.pi or time_s-self.search_started>22.:
            target=self.grid[self.grid_index]
            if np.linalg.norm(target-self.robot)<.8:
                self.grid_index=(self.grid_index+1)%len(self.grid);target=self.grid[self.grid_index]
                self.search_started=time_s;self.scan_progress=0.
            desired=math.atan2(target[1]-self.robot[1],target[0]-self.robot[0])
            error=wrap(desired-self.yaw)
            brake=.35 if abs(error)>.65 else (.2 if abs(error)>.3 else .05)
            return target.copy(),desired,brake
        desired=self.yaw+self.search_direction*.8
        target=self.robot+1.5*np.array([math.cos(desired),math.sin(desired)])
        return target,desired,.35

    def update(self,obs,time_s):
        c,s=float(obs[11]),float(obs[12]);rotation=np.array([[c,-s],[s,c]])
        self.yaw=math.atan2(s,c);self.robot=np.array([7.,0.])-rotation@np.asarray(obs[9:11])
        if self.previous_robot is not None and time_s>self.previous_time:
            measured=float(np.linalg.norm(self.robot-self.previous_robot)/(time_s-self.previous_time))
            self.speed=.8*self.speed+.2*measured
        self.observer.update(obs,self.robot,self.yaw,time_s)
        self.ball=self.observer.point;self.last_seen=self.observer.last_seen
        age=time_s-self.last_seen;quality=shot_quality(self.ball) if self.ball is not None else 0.
        reason=None
        if self.ball is None or age>1.5:
            self.arrived=False
            phase='SEARCH';waypoint,desired,brake=self.search(time_s)
        else:
            distance=float(np.linalg.norm(self.ball-self.robot))
            if distance>.85:self.arrived=False
            if distance<=.68 and age<=.25 and self.speed<.18 and -float(obs[2])>.8:self.arrived=True
            if not self.arrived or self.navigation_only:
                # First reach the observed ball and brake while facing it.
                # Goal-side positioning is a subsequent football skill.
                bearing=self.ball-self.robot;bearing/=max(distance,1e-9)
                waypoint=self.ball-bearing*.4
                gap=max(0.,distance-.4)
                desired=math.atan2(bearing[1],bearing[0])
                brake=float(np.clip(1.-gap/2.,0.,1.))
                if abs(wrap(desired-self.yaw))>.6 and distance>1.2:brake=min(brake,.35)
                phase='ARRIVED' if self.arrived else 'APPROACH'
                if self.arrived:brake=1.
                return self.finish(phase,waypoint,quality,reason,desired,brake,time_s)
            goal_direction=np.array([7.,0.])-self.ball;goal_direction/=max(np.linalg.norm(goal_direction),1e-9)
            heading_goal=math.atan2(goal_direction[1],goal_direction[0])
            behind=self.ball-goal_direction*.4
            offset=self.robot-self.ball
            in_front=float(offset@goal_direction)>.25
            side=float(offset@np.array([-goal_direction[1],goal_direction[0]]))
            waypoint=behind.copy();phase='APPROACH'
            if in_front and distance>1.:
                sign=1. if side>=0 else -1.
                waypoint=behind+sign*np.array([-goal_direction[1],goal_direction[0]])*.9
            waypoint=np.clip(waypoint,[-6.5,-4.],[6.5,4.])
            gap=float(np.linalg.norm(waypoint-self.robot))
            desired=math.atan2(waypoint[1]-self.robot[1],waypoint[0]-self.robot[0]) if gap>.18 else heading_goal
            heading_error=abs(wrap(desired-self.yaw))
            brake=float(np.clip(1.-gap/2.,0.,1.))
            if heading_error>.6 and distance>1.2:brake=min(brake,.35)
            heading_good=abs(wrap(heading_goal-self.yaw))<.6
            handoff=distance<=.8 and age<=.25 and self.speed<.18 and heading_good and -float(obs[2])>.8
            retain=self.phase in ('DRIBBLE','SHOOT') and distance<1.15 and age<=.8
            ready=quality>=.38 and 1.3<=np.linalg.norm(self.ball-[7.,0.])<=4.2 and abs(self.ball[1])<=1.5
            if self.atlas:ready=quality>=.25 and np.linalg.norm(self.ball-self.target_for(self.ball))<.7
            if handoff or retain:
                phase='SHOOT' if ready and distance<=.65 and age<=.25 and heading_good else 'DRIBBLE'
                self.shooting_target=self.target_for(self.ball)
                direction=self.shooting_target-self.ball;direction/=max(np.linalg.norm(direction),1e-9)
                waypoint=np.array([7.,0.]) if phase=='SHOOT' else self.ball+direction*.8
                desired=heading_goal;brake=1.
            elif distance<1.05:
                phase='SETTLE';reason='APPROACH_AND_SETTLE_BEFORE_HANDOFF'
                if gap<.3:desired=heading_goal;brake=1.
        return self.finish(phase,waypoint,quality,reason,desired,brake,time_s)

    def finish(self,phase,waypoint,quality,reason,desired,brake,time_s):
        if phase!=self.phase or not self.transitions:self.transitions.append(dict(time_s=float(time_s),phase=phase))
        self.phase=phase;self.last_time=float(time_s);self.previous_time=float(time_s)
        self.previous_robot=self.robot.copy();self.previous_yaw=self.yaw
        return MotionDecision(phase,waypoint.copy(),None if self.ball is None else self.ball.copy(),quality,reason,desired,brake)


class MotionFootballPolicy(TacticalPolicy):
    """The planner receives raw vision; the motor receives explicit commands."""
    def __init__(self,dribbler,expert,atlas=None,shooter=None,navigation_only=False):
        super().__init__(expert,atlas)
        self.tactics=MotionTactics(atlas,navigation_only);self.dribbler=dribbler;self.shooter=shooter
        self.motor=MovementPolicy(expert,angle=.35);self.navigation_only=navigation_only
        self.active_skill='motion_search';self.braking=0.;self.steering=0.

    def forward(self,obs,history):
        commanded,command_history=self.prepare(obs);decision=self.last_decision
        self.braking+=float(np.clip(decision.braking-self.braking,-.01,.01))
        measured=math.atan2(float(obs[0,12]),float(obs[0,11]))
        angle=float(np.clip(1.2*wrap(decision.desired_heading-measured)-.12*float(obs[0,5]),-.35,.35))
        self.steering+=float(np.clip(angle-self.steering,-.02,.02))
        movement=self.motor.command_action(obs,self.steering,self.braking)
        if not self.navigation_only and decision.phase=='SHOOT':
            self.active_skill='shooting';return (self.shooter or self.expert)(obs,history)
        if not self.navigation_only and decision.phase=='DRIBBLE':
            self.active_skill='dribble';return self.dribbler(commanded,command_history)
        self.active_skill='motion_'+decision.phase.lower()
        return movement
