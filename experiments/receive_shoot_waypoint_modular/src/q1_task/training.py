"""PPO dribble-skill adapter. Referee and physical ball motion remain authoritative."""
import traceback
import json
from types import SimpleNamespace
import numpy as np
import torch
from q1_demo.config import CHECKPOINT
from .environment import MatchEnv
from .tactics import Tactics,shooting_position
from expert.policy import ActorCritic


def pace_reward(forward,lateral,robot_forward,cap):
    desired=float(np.clip(robot_forward+.1,.1,cap))
    matching=4.*np.exp(-((forward-desired)/.15)**2)-1. if forward>.05 else -.5
    return .02*(matching-2.*min(lateral*lateral,4.))


class DribbleTrainingEnv:
    def __init__(self,seed,cohort,seconds,full_sequence=False,atlas=None,ball_pace=None):
        self.seed=seed;self.match=MatchEnv(seed,cohort,seconds)
        self.full_sequence=full_sequence;self.atlas=atlas
        self.ball_pace=ball_pace
        self.expert=ActorCritic(self.match.player.cfg)
        self.expert.load_state_dict(torch.load(CHECKPOINT,map_location='cpu',weights_only=True)['model'])
        self.expert.eval()
        self.reset(same_layout=True)

    def prepare(self,real_obs):
        self.real_obs=real_obs
        d=self.tactics.update(real_obs,float(self.match.player.data.time))
        self.decision=d
        if d.phase=='SHOOT' and self.previous_phase!='SHOOT':self.match.audit_shot_request()
        self.previous_phase=d.phase
        c,s=float(real_obs[11]),float(real_obs[12]);rotation=np.array([[c,s],[-s,c]])
        cmd=real_obs.copy();cmd[9:11]=rotation@(d.waypoint-self.tactics.robot)
        return cmd

    def privileged(self):
        p=self.match.player
        return np.asarray([*(p.data.qpos[p.ball_addr:p.ball_addr+2]/[7.,4.5]),
            *(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]/2),p.data.qpos[p.root_addr+2],
            float(self.match.first_touch is not None),self.match.dribble_m,
            max(0.,1-p.data.time/self.match.seconds)],dtype=np.float32)

    def reset(self,same_layout=False):
        if not same_layout:self.seed+=1000003;self.match.reset(self.seed)
        self.tactics=Tactics(self.atlas);self.previous_phase=None;self.partial_bonus_paid=False;self.lost_control_seconds=0.
        p=self.match.player
        self.actual_history=np.repeat(p.prepared_observation[None],50,0)
        self.target=self.tactics.target_for(self.match.layout['ball_xy'])
        self.previous_target_distance=float(np.linalg.norm(np.asarray(self.match.layout['ball_xy'])-self.target))
        self.previous_ball_distance=self.match.base.ball_distance()
        return self.prepare(p.prepared_observation.copy()),self.privileged()

    def step(self,action):
        p=self.match.player
        phase=self.decision.phase
        active=phase=='DRIBBLE' and p.data.time>=.9
        if phase!='DRIBBLE':
            with torch.inference_mode():
                action=self.expert(torch.from_numpy(self.real_obs[None]),torch.from_numpy(self.actual_history[None]))[0].numpy()
        scale=float(np.clip((p.data.time-.5)/.4,0,1))
        old_action=p.actions.copy();before=self.match.dribble_m
        obs,cause=self.match.step(np.asarray(action)*scale)
        self.actual_history=np.concatenate((obs[None],self.actual_history[:-1]),0)
        ball=p.data.qpos[p.ball_addr:p.ball_addr+2]
        velocity=p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]
        distance=self.match.base.ball_distance()
        target_distance=float(np.linalg.norm(ball-self.target))
        direction=(self.target-ball)/max(target_distance,1e-9)
        along=float(direction@velocity);side=float(direction[0]*velocity[1]-direction[1]*velocity[0])
        controlled=self.match.first_touch is not None and distance<.8 and np.linalg.norm(velocity)<1.5 and -obs[2]>.65
        reward=.02*(.1-2.*max(0.,1.+float(obs[2])))
        reward+=2.*float(np.clip(self.previous_ball_distance-distance,-.1,.1)) if not controlled else 0.
        if controlled:
            reward+=(4. if self.ball_pace is not None else 10.)*float(np.clip(self.previous_target_distance-target_distance,-.1,.1))
            if self.ball_pace is not None:
                v=p.model.jnt_dofadr[p.root_joint]
                robot_forward=float(direction@p.data.qvel[v:v+2])
                reward+=pace_reward(along,side,robot_forward,self.ball_pace)
            else:reward+=.02*(2.*np.clip(along,0,.6)-2.*min(side*side,4.))
            reward+=3.*max(0.,self.match.dribble_m-before)
        reward-=.02*4.*max(0.,np.linalg.norm(velocity)-1.2)**2
        reward-=.02*min(3.,max(0.,distance-.8)) if self.match.first_touch is not None else 0.
        reward-=.02*float(np.square(p.actions-old_action).mean())
        if p.data.time>2 and np.linalg.norm(velocity)<.05:reward-=.02*.2
        partial=self.match.dribble_m>=1. and self.match.controlled_seconds>=.5 and self.match.touch_events>=2
        # A training-stage failure, not a football foul. Avoid spending long
        # rollouts on frozen-expert chasing after the dribbler has lost the ball.
        lost=self.match.first_touch is not None and distance>1.5 and phase!='SHOOT'
        self.lost_control_seconds=self.lost_control_seconds+.02 if lost else 0.
        if not cause and self.lost_control_seconds>=.5:
            cause='lost_control_training_reset';reward-=10.
        if partial and not cause and not self.full_sequence:
            cause='dribble_stage_success';reward+=20.
        if partial and self.full_sequence and not self.partial_bonus_paid:
            reward+=10.;self.partial_bonus_paid=True
        full_success=self.match.outcome(SimpleNamespace(tactics=self.tactics))['sequence_success'] if cause else False
        if cause in ('fall','illegal_arm_contact'):reward-=20.
        elif cause in ('throw_in','goal_kick','corner_kick','own_goal'):reward-=15.
        # A direct goal before the dribble objective is not a stage success.
        elif cause=='goal':reward+=50. if full_success else -5.
        meta=None
        if cause:
            meta=dict(termination=cause,verified_success=full_success,task_success=full_success if self.full_sequence else partial,
                scenario=self.match.cohort,controlled_dribble_m=self.match.dribble_m,
                full_sequence_stage=self.full_sequence,legal_goal=self.match.referee.event=='goal',
                controlled_seconds=self.match.controlled_seconds,touch_events=self.match.touch_events,
                duration_s=float(p.data.time),rule_event=self.match.referee.event)
        self.previous_ball_distance=distance;self.previous_target_distance=target_distance
        return self.prepare(obs),self.privileged(),float(reward),cause is not None and cause!='collector_limit',cause=='collector_limit',meta,active


def worker(connection,seeds,cohorts,seconds,focus_unused=False,reward_version='controlled-dribble',shot_atlas=None,ball_pace=None):
    try:
        torch.set_num_threads(1);torch.manual_seed(seeds[0])
        atlas=json.loads(shot_atlas.read_text(encoding='utf-8')) if shot_atlas else None
        envs=[DribbleTrainingEnv(s,c,seconds,reward_version=='dribble-sequence',atlas,ball_pace) for s,c in zip(seeds,cohorts)]
        connection.send(('ready',[(e.prepare(e.real_obs),e.privileged()) for e in envs]))
        while True:
            command,payload=connection.recv()
            if command=='close':return
            rows=[]
            for e,a in zip(envs,payload):
                obs,priv,reward,term,trunc,meta,active=e.step(a)
                reset=e.reset() if term or trunc else None
                rows.append((obs,priv,reward,term,trunc,meta,reset,active))
            connection.send(('step',rows))
    except BaseException:
        try:connection.send(('error',traceback.format_exc()))
        except (OSError,EOFError):pass
    finally:connection.close()
