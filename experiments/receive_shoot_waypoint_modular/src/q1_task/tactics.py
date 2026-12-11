"""Observation-only ball memory and geometric shot-selection experiment."""
from dataclasses import dataclass
from collections import deque
import math
import numpy as np
import torch


def goal_opening(ball):
    ball=np.asarray(ball,dtype=float)
    a=np.array([7.,-1.2])-ball;b=np.array([7.,1.2])-ball
    return float(math.acos(np.clip(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-9),-1,1)))


def shot_quality(ball):
    """Geometric score, not a calibrated probability of scoring."""
    x,y=map(float,ball)
    if x>=6.6 or abs(y)>4.15:return 0.
    distance=math.hypot(7-x,y)
    return float(np.clip(goal_opening(ball)/1.2,0,1)*math.exp(-distance/10))


def shooting_position(ball):
    ball=np.asarray(ball,dtype=float)
    candidates=[np.array([x,y]) for x in (3.,4.,5.) for y in (-1.,0.,1.)]
    return max(candidates,key=lambda p:shot_quality(p)-.025*np.linalg.norm(p-ball)).copy()


@dataclass
class Decision:
    phase:str
    waypoint:np.ndarray
    estimated_ball:np.ndarray|None
    quality:float
    shot_block_reason:str|None=None


class Tactics:
    def __init__(self,atlas=None,shot_gate='reachable',near_ball_memory_seconds=1.,dribble_entry_distance=1.,dribble_exit_distance=1.4):
        self.ball=None;self.last_seen=-float('inf');self.last_time=0.
        self.robot=np.zeros(2);self.yaw=0.
        self.phase='SEARCH';self.transitions=[]
        self.shooting_target=None
        self.atlas=atlas
        self.shot_gate=shot_gate
        self.near_ball_memory_seconds=near_ball_memory_seconds
        self.dribble_entry_distance=dribble_entry_distance;self.dribble_exit_distance=dribble_exit_distance

    def target_for(self,ball):
        if not self.atlas:return shooting_position(ball)
        cells=[c for c in self.atlas['cells'] if c['trials']>=5 and c['ball_xy'][0]>=1.
               and shot_quality(c['ball_xy'])>=.25]
        if not cells:return shooting_position(ball)
        cell=max(cells,key=lambda c:c['wilson95'][0]-.025*np.linalg.norm(np.asarray(c['ball_xy'])-ball))
        return np.array(cell['ball_xy'],dtype=float)

    def update(self,obs,time_s):
        # Original proprioceptive/localization features: relative goal, base yaw.
        # No true simulator ball position is read by this planner.
        c,s=float(obs[11]),float(obs[12]);rotation=np.array([[c,-s],[s,c]])
        self.yaw=math.atan2(s,c)
        self.robot=np.array([7.,0.])-rotation@np.asarray(obs[9:11])
        if obs[8]>.5:
            measured=self.robot+rotation@np.asarray(obs[6:8])
            if self.ball is None or time_s-self.last_seen>1.:
                self.ball=measured
            else:self.ball=.65*self.ball+.35*measured
            self.last_seen=float(time_s)
        stale=time_s-self.last_seen;shot_block_reason=None
        # Bounded occlusion experiment: keep the previous near-ball dribbler
        # through a short blind interval. No simulator ball coordinates/velocity
        # enter this estimate, and stale memory still cannot authorize a shot.
        near_memory=(self.ball is not None and self.phase=='DRIBBLE' and
            np.linalg.norm(self.ball-self.robot)<=1. and stale<=self.near_ball_memory_seconds)
        if self.ball is None or (stale>1. and not near_memory):
            phase='SEARCH'
            # Turning waypoint changes with the robot's heading. The low-level
            # expert is still responsible for generating physically stable turns.
            angle=self.yaw+1.1
            waypoint=self.robot+2.5*np.array([math.cos(angle),math.sin(angle)])
            quality=0.
        else:
            quality=shot_quality(self.ball)
            distance=float(np.linalg.norm(self.ball-self.robot))
            target=self.target_for(self.ball)
            ready=quality>=.38 and 1.3<=np.linalg.norm(self.ball-[7.,0.])<=4.2 and abs(self.ball[1])<=1.5
            if self.atlas:
                ready=quality>=.25 and np.linalg.norm(self.ball-target)<.7
            if ready:
                phase='SHOOT';waypoint=np.array([7.,0.])
                if self.shot_gate=='reachable':
                    goal_direction=np.array([7.,0.])-self.ball
                    desired_yaw=math.atan2(goal_direction[1],goal_direction[0])
                    heading_error=abs(math.atan2(math.sin(desired_yaw-self.yaw),math.cos(desired_yaw-self.yaw)))
                    in_front=float((self.ball-self.robot)@np.array([c,s]))>.05
                    if distance>.65:
                        phase='APPROACH';shot_block_reason='BALL_OUT_OF_REACH'
                    elif stale>.25:
                        phase='REACQUIRE_BALL';shot_block_reason='STALE_BALL_OBSERVATION'
                    elif not in_front or heading_error>.6:
                        phase='ALIGN';shot_block_reason='ROBOT_NOT_ALIGNED'
            elif distance>(self.dribble_exit_distance if self.phase=='DRIBBLE' else self.dribble_entry_distance):
                phase='APPROACH'
                direction=(target-self.ball)/max(np.linalg.norm(target-self.ball),1e-9)
                waypoint=self.ball+direction*1.2
            else:
                phase='DRIBBLE'
                self.shooting_target=target
                delta=self.shooting_target-self.ball
                waypoint=self.ball+delta/max(np.linalg.norm(delta),1e-9)*.8
        # Keep commanded waypoints inside the playable rectangle except when
        # explicitly shooting at the real goal. This does not clamp physical state.
        if phase!='SHOOT' and shot_block_reason is None:waypoint=np.clip(waypoint,[-6.5,-4.],[6.5,4.])
        if phase!=self.phase or not self.transitions:
            self.transitions.append(dict(time_s=float(time_s),phase=phase))
        self.phase=phase;self.last_time=float(time_s)
        return Decision(phase,waypoint.copy(),None if self.ball is None else self.ball.copy(),quality,shot_block_reason)


class TacticalPolicy(torch.nn.Module):
    """Experimental command conditioning of the expert's goal-vector features.

    The expert was trained for kicking, not for these local waypoints. This
    adapter is an explicit experiment and does not establish dribbling capability.
    Ball measurements and executed-action history remain sensor-driven.
    """
    def __init__(self,expert,atlas=None,shot_gate='reachable',near_ball_memory_seconds=1.):
        super().__init__();self.expert=expert;self.tactics=Tactics(atlas,shot_gate,near_ball_memory_seconds);self.steps=0
        self.command_history=None;self.last_decision=None
        self.search_started=0.

    def use_navigation(self,sensor,decision,time_s):
        return False

    def prepare(self,obs):
        sensor=obs.detach().cpu().numpy()[0]
        d=self.tactics.update(sensor,self.steps*.02)
        c,s=float(sensor[11]),float(sensor[12]);rotation=np.array([[c,s],[-s,c]])
        commanded=obs.clone()
        goal=rotation@(d.waypoint-self.tactics.robot)
        was_navigating=getattr(self,'navigation_active',False)
        self.navigation_active=self.use_navigation(sensor,d,self.steps*.02)
        if self.navigation_active:
            length=None
            if d.phase=='SEARCH':
                if not was_navigating or self.last_decision is None or self.last_decision.phase!='SEARCH':self.search_started=self.steps*.02
                elapsed=self.steps*.02-self.search_started
                if getattr(self,'goal_area_search',False):length=None
                else:length=2.5 if getattr(self,'navigation_mode','expert')=='recover' else 2.5+3.5*float(np.clip((elapsed-2.)/3.,0.,1.))
            elif d.phase in ('APPROACH','REACQUIRE_BALL','ALIGN','DRIBBLE'):
                # Turn gently when the sensed target is beside/behind the body;
                # use the longer walking command once facing it.
                heading_cos=float(goal[0]/max(np.linalg.norm(goal),1e-9))
                length=8. if getattr(self,'goal_area_search',False) else 2.5+5.5*float(np.clip(heading_cos/.8,0.,1.))
            if length is not None:
                # Preserve direction while avoiding the actor's near-goal stop.
                # Search ramps after stance settles instead of demanding an
                # aggressive turn at the static start. No physical state moves.
                goal*=length/max(np.linalg.norm(goal),1e-9)
        commanded[0,9:11]=torch.as_tensor(goal,dtype=obs.dtype,device=obs.device)
        frame=commanded[0].detach().clone()
        if self.command_history is None:self.command_history=frame[None].repeat(50,1)
        else:self.command_history=torch.cat((frame[None],self.command_history[:-1]),0)
        self.last_decision=d;self.steps+=1
        return commanded,self.command_history[None]

    def forward(self,obs,history):
        commanded,command_history=self.prepare(obs)
        return self.expert(commanded,command_history)


class HybridPolicy(TacticalPolicy):
    """Expert for search/approach/shoot; separate trainable actor for dribbling."""
    def __init__(self,dribbler,expert,atlas=None,handoff_seconds=0.,shot_gate='reachable',shooter=None,near_ball_memory_seconds=1.,navigation_mode='expert',searcher=None):
        super().__init__(expert,atlas,shot_gate,near_ball_memory_seconds)
        self.dribbler=dribbler
        self.shooter=shooter;self.active_skill='expert'
        self.searcher=searcher
        self.search_latched=False;self.search_seen_frames=0
        self.goal_area_search=False
        self.navigation_mode=navigation_mode
        self.navigation_trace=deque();self.recovery_until=0.;self.recovery_next=0.;self.recovery_kind=None;self.recovery_count=0
        if navigation_mode=='active':
            self.tactics.dribble_entry_distance=.65;self.tactics.dribble_exit_distance=.95
        self.handoff_seconds=handoff_seconds
        self.previous_mode=None;self.handoff_start=0;self.handoff_action=None

    def use_navigation(self,sensor,decision,time_s):
        self.goal_area_search=False
        if self.navigation_mode=='active':return decision.phase in ('SEARCH','APPROACH','REACQUIRE_BALL','ALIGN')
        if self.navigation_mode!='recover':return False
        self.navigation_trace.append((time_s,self.tactics.robot.copy(),self.tactics.yaw))
        while self.navigation_trace and self.navigation_trace[0][0]<time_s-3.-1e-9:self.navigation_trace.popleft()
        # A near-goal invisible-ball state makes the original expert stop at
        # the goal and makes newly learned broad turns risk striking the frame.
        # Use a gentle turn from the start in this known localization region.
        sensed_distance=(np.linalg.norm(decision.estimated_ball-self.tactics.robot) if decision.estimated_ball is not None else float('inf'))
        if (decision.phase in ('SEARCH','APPROACH','REACQUIRE_BALL','ALIGN') and sensed_distance>2. and
            self.tactics.robot[0]>5.5 and abs(self.tactics.robot[1])<1.8):
            self.goal_area_search=True;self.search_latched=False;return True
        if self.searcher is not None:
            self.search_seen_frames=self.search_seen_frames+1 if sensor[8]>.5 else 0
            if self.search_latched:
                if self.search_seen_frames>=3:
                    self.search_latched=False;self.recovery_until=0.;self.recovery_next=time_s+2.;return False
                return True
        if self.searcher is not None and decision.phase!='SEARCH':
            if self.recovery_kind=='SEARCH' and time_s<self.recovery_until:
                self.recovery_until=0.;self.recovery_next=time_s+2.
            return False
        near_distance=(np.linalg.norm(decision.estimated_ball-self.tactics.robot)
            if decision.estimated_ball is not None else float('inf'))
        eligible=decision.phase in ('SEARCH','APPROACH','REACQUIRE_BALL','ALIGN') or (decision.phase=='DRIBBLE' and near_distance>.55)
        if not eligible:return False
        if time_s<self.recovery_until:
            if self.recovery_kind=='SEARCH' and decision.phase!='SEARCH':
                self.recovery_until=0.;self.recovery_next=time_s+2.;return False
            return True
        if time_s<self.recovery_next or time_s-self.navigation_trace[0][0]<2.98:return False
        samples=list(self.navigation_trace)
        displacement=max(np.linalg.norm(x[1]-samples[0][1]) for x in samples)
        turning=sum(abs(math.atan2(math.sin(b[2]-a[2]),math.cos(b[2]-a[2]))) for a,b in zip(samples,samples[1:]))
        if displacement>=.12 or turning>=.3:return False
        self.recovery_kind=decision.phase
        if self.searcher is not None:self.search_latched=True
        self.recovery_until=float('inf') if decision.phase=='SEARCH' else time_s+2.
        self.recovery_next=self.recovery_until+2.;self.recovery_count+=1
        return True

    def forward(self,obs,history):
        commanded,command_history=self.prepare(obs)
        mode='dribble' if self.last_decision.phase=='DRIBBLE' else 'expert'
        if self.navigation_active:
            label='approach' if self.last_decision.phase=='DRIBBLE' else self.last_decision.phase.lower()
            mode=('recover_' if self.navigation_mode=='recover' else 'navigate_')+label
            if self.search_latched:mode='recover_search'
            if self.goal_area_search:mode='navigate_'+self.last_decision.phase.lower()
        if self.shooter is not None and self.last_decision.estimated_ball is not None:
            ball=self.last_decision.estimated_ball
            distance=float(np.linalg.norm(ball-self.tactics.robot))
            desired_yaw=math.atan2(-ball[1],7.-ball[0])
            heading=abs(math.atan2(math.sin(desired_yaw-self.tactics.yaw),math.cos(desired_yaw-self.tactics.yaw)))
            fresh=(self.steps-1)*.02-self.tactics.last_seen<=.25
            position_ready=self.last_decision.phase=='SHOOT' or self.last_decision.shot_block_reason is not None
            if position_ready and .25<=distance<=1.5 and heading<1. and fresh:
                mode='shooter'
        self.active_skill=mode
        if mode=='recover_search' and self.searcher is not None:
            self.active_skill='learned_search';result=self.searcher(obs,history)
        elif mode=='shooter':result=self.shooter(obs,history)
        elif mode=='dribble':result=self.dribbler(commanded,command_history)
        elif mode.startswith(('navigate_','recover_')):result=self.expert(commanded,command_history)
        else:result=self.expert(obs,history)
        if self.previous_mode is not None and mode!=self.previous_mode:
            self.handoff_start=self.steps;self.handoff_action=obs[:,57:79].clone()
        self.previous_mode=mode
        if self.handoff_action is not None and self.handoff_seconds>0:
            alpha=min(1.,(self.steps-self.handoff_start)*.02/self.handoff_seconds)
            result=self.handoff_action*(1-alpha)+result*alpha
        return result
