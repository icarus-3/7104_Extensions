"""Learn close ball control from actual sensed-navigation handoff states."""
import argparse,hashlib,json,math,traceback
from pathlib import Path
import numpy as np
import torch
from q1_demo.config import CHECKPOINT
from q1_demo.session import write_json
from q1_demo.startup import StartupBlend
from .environment import MatchEnv
from .navigation import SensedBall,MotionFootballPolicy
from .tactics import Decision,shooting_position,shot_quality
from .locomotion import GroundAudit
from .shot_states import capture,restore,load_bank
from expert.policy import ActorCritic


class DribbleCommand:
    """Raw sensed ball channels; a fixed sensed-world destination commands carry."""
    def __init__(self, approach_scale=None):
        self.observer=SensedBall();self.target=None;self.history=None
        self.robot=np.zeros(2);self.speed=0.;self.previous_robot=None;self.previous_time=None
        self.approach_scale=approach_scale

    def update(self,obs,time_s):
        c,s=float(obs[11]),float(obs[12]);rotation=np.array([[c,-s],[s,c]])
        yaw=math.atan2(s,c);self.robot=np.array([7.,0.])-rotation@np.asarray(obs[9:11])
        if self.previous_robot is not None and time_s>self.previous_time:
            self.speed=.8*self.speed+.2*float(np.linalg.norm(self.robot-self.previous_robot)/(time_s-self.previous_time))
        self.observer.update(obs,self.robot,yaw,time_s)
        ball=self.observer.point;command=obs.copy()
        if ball is not None:
            if self.target is None:self.target=shooting_position(ball)
            direction=self.target-ball;remaining=np.linalg.norm(direction)
            direction/=max(remaining,1e-9)
            lookahead=.8 if self.approach_scale is None else float(np.clip(remaining*self.approach_scale,.08,.8))
            waypoint=ball+direction*lookahead
            command[9:11]=rotation.T@(waypoint-self.robot)
        else:waypoint=np.array([7.,0.])
        self.history=np.repeat(command[None],50,0) if self.history is None else np.concatenate((command[None],self.history[:-1]),0)
        self.previous_robot=self.robot.copy();self.previous_time=float(time_s)
        self.decision=Decision('DRIBBLE',waypoint,None if ball is None else ball.copy(),shot_quality(ball) if ball is not None else 0.)
        return command

    def ready(self,time_s):
        ball=self.observer.point
        return bool(time_s>=1. and ball is not None and time_s-self.observer.last_seen<=.3 and
                    np.linalg.norm(ball-self.robot)<=1.25 and self.speed<1.1)

    def snapshot(self,time_s):
        return dict(point=self.observer.point.tolist(),candidate=self.observer.candidate.tolist(),streak=self.observer.streak,
            last_seen=self.observer.last_seen-time_s,target=self.target.tolist(),robot=self.robot.tolist(),speed=self.speed)

    def reinstate(self,state,history):
        self.observer.point=np.array(state['point']);self.observer.candidate=np.array(state['candidate'])
        self.observer.streak=state['streak'];self.observer.last_seen=state['last_seen']
        self.target=np.array(state['target']);self.robot=np.array(state['robot']);self.speed=state['speed']
        self.previous_robot=self.robot.copy();self.previous_time=0.;self.history=history.copy()


def blend_handoff(action,initial,time_s):
    fraction=float(np.clip(time_s/.3,0.,1.))
    return initial+(action-initial)*fraction


class CarryPolicy(torch.nn.Module):
    """Freeze the verified navigator, then use the trainable carry specialist."""
    def __init__(self,dribbler,expert,*,approach_scale=None):
        super().__init__();self.dribbler=dribbler
        self.navigator=MotionFootballPolicy(expert,expert,navigation_only=True)
        self.commander=DribbleCommand(approach_scale=approach_scale);self.steps=0;self.handoff_time=None
        self.active_skill='motion_search';self.last_decision=None;self.just_handed_off=False

    @property
    def tactics(self):return self.navigator.tactics

    def forward(self,obs,history):
        time_s=self.steps*.02;self.steps+=1
        raw=obs.detach().cpu().numpy()[0];cmd=self.commander.update(raw,time_s)
        motion=self.navigator(obs,history);self.just_handed_off=False
        if self.handoff_time is None and self.commander.ready(time_s) and -float(raw[2])>.85:
            self.handoff_time=time_s;self.initial_action=obs[:,57:79].clone();self.just_handed_off=True
        if self.handoff_time is None:
            self.active_skill=self.navigator.active_skill;self.last_decision=self.navigator.last_decision
            return motion
        self.active_skill='learned_dribble';self.last_decision=self.commander.decision
        command=torch.as_tensor(cmd[None],dtype=obs.dtype,device=obs.device)
        causal=torch.as_tensor(self.commander.history[None],dtype=obs.dtype,device=obs.device)
        action=self.dribbler(command,causal)
        return blend_handoff(action,self.initial_action,time_s-self.handoff_time)


class DribbleAudit:
    """New touches, continuous control and progress after handoff, from physics."""
    def __init__(self,env,ground=None):
        self.env=env;self.ground=ground or GroundAudit(env);self.active=False
        original=env.on_physics
        def observe():original();self.observe()
        env.on_physics=observe

    def start(self,target):
        p=self.env.player;self.target=np.array(target,dtype=float)
        self.started=float(p.data.time);self.initial_ball=p.data.qpos[p.ball_addr:p.ball_addr+2].copy()
        self.initial_target_distance=float(np.linalg.norm(self.initial_ball-self.target))
        self.touches=0;self.touching=self.env.touching;self.seconds=0.;self.anchor=None;self.metres=0.
        self.max_tilt=0.;self.min_height=float('inf');self.ground_start=self.ground.bad_time
        self.active=True

    def observe(self):
        if not self.active:return
        e=self.env;p=e.player;ball=p.data.qpos[p.ball_addr:p.ball_addr+2]
        if e.touching and not self.touching:self.touches+=1
        self.touching=e.touching
        q=p.data.qpos[p.root_addr+3:p.root_addr+7];up=1-2*(q[1]**2+q[2]**2)
        self.max_tilt=max(self.max_tilt,math.degrees(math.acos(float(np.clip(up,-1.,1.)))))
        self.min_height=min(self.min_height,float(p.data.qpos[p.root_addr+2]))
        speed=float(np.linalg.norm(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]))
        if self.touches>0 and e.base.ball_distance()<.8 and speed<1.5 and up>.8:
            if self.anchor is None:self.anchor=ball.copy()
            self.metres=max(self.metres,float(np.linalg.norm(ball-self.anchor)))
            self.seconds+=float(p.model.opt.timestep)
        else:self.anchor=None

    def metrics(self):
        if not self.active:return dict(dribble_stage_success=False)
        e=self.env;p=e.player;ball=p.data.qpos[p.ball_addr:p.ball_addr+2]
        progress=self.initial_target_distance-float(np.linalg.norm(ball-self.target))
        distance=e.base.ball_distance();speed=float(np.linalg.norm(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]))
        ground=self.ground.bad_time-self.ground_start
        success=bool(not e.referee.event and self.metres>=1. and self.seconds>=2. and self.touches>=2 and
            progress>=.8 and distance<=.8 and speed<=.8 and self.max_tilt<30. and self.min_height>=.28 and ground<.02)
        return dict(dribble_stage_success=success,carry_continuous_m=self.metres,carry_control_seconds=self.seconds,
            carry_new_touches=self.touches,carry_target_progress_m=progress,carry_ball_distance_m=distance,
            carry_ball_speed_m_s=speed,carry_max_tilt_deg=self.max_tilt,carry_min_height_m=self.min_height,
            carry_nonfoot_ground_seconds=ground,handoff_time_s=self.started)


class ArrivalDribbleEnv:
    def __init__(self,seed,frames,seconds=20.,ball_pace=None):
        self.env=MatchEnv(seed,'dribble',seconds);self.frames=frames;self.rng=np.random.default_rng(seed)
        self.ball_pace=ball_pace
        self.audit=DribbleAudit(self.env);self.initial=self.reset()

    def privileged(self):
        e=self.env;p=e.player;relative=p.data.qpos[p.ball_addr:p.ball_addr+2]-p.data.qpos[p.root_addr:p.root_addr+2]
        return np.asarray([*(relative/2),*(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]/2),p.data.qpos[p.root_addr+2],
            self.audit.metres,max(0.,1-p.data.time/e.seconds),float(self.audit.touches>0)],dtype=np.float32)

    def reset(self,index=None):
        self.frame_id=int(self.rng.integers(len(self.frames))) if index is None else int(index);frame=self.frames[self.frame_id]
        restore(self.env,frame);self.commander=DribbleCommand()
        self.commander.reinstate(json.loads(str(frame['carry_state'])),frame['carry_history'])
        ground=self.audit.ground;ground.off[:]=0.;ground.steps[:]=0;ground.bad_time=0.;ground.bad_bodies.clear()
        self.audit.start(self.commander.target);self.initial_action=frame['actions'].copy();self.lost=0.
        self.previous_target=self.audit.initial_target_distance;self.previous_distance=self.env.base.ball_distance();self.previous_touches=0
        return self.commander.history[0].copy(),self.privileged(),self.commander.history.copy()

    def step(self,action):
        e=self.env;p=e.player;elapsed=float(p.data.time);old=p.actions.copy()
        obs,cause=e.step(blend_handoff(np.asarray(action),self.initial_action,elapsed))
        m=self.audit.metrics();distance=m['carry_ball_distance_m'];speed=m['carry_ball_speed_m_s']
        ball=p.data.qpos[p.ball_addr:p.ball_addr+2];v=p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]
        remaining=float(np.linalg.norm(ball-self.commander.target));direction=(self.commander.target-ball)/max(remaining,1e-9)
        along=float(direction@v);side=float(direction[0]*v[1]-direction[1]*v[0])
        controlled=self.audit.touches>0 and distance<.8 and speed<1.5 and -obs[2]>.8
        reward=.02*(.1-3.*max(0.,1.+float(obs[2])))-.02*.5*float(np.square(p.actions-old).mean())
        if controlled:
            reward+=(2. if self.ball_pace is not None else 6.)*float(np.clip(self.previous_target-remaining,-.06,.06))
            root_v=p.model.jnt_dofadr[p.root_joint];desired=float(np.clip(direction@p.data.qvel[root_v:root_v+2]+.06,.12,self.ball_pace or .45))
            matching=(3. if self.ball_pace is not None else 2.)*math.exp(-((along-desired)/.18)**2)-.5 if along>.025 else -.6
            reward+=.02*(matching-3.*min(side*side,4.)+.3)
        else:reward+=1.5*float(np.clip(self.previous_distance-distance,-.06,.06))
        reward-=.02*((30. if self.ball_pace is not None else 4.)*max(0.,speed-(self.ball_pace or .8))**2+2.*max(0.,distance-.8))
        reward+=(1. if self.ball_pace is not None else .2)*max(0,min(self.audit.touches,4)-min(self.previous_touches,4))
        self.lost=self.lost+.02 if distance>1.3 else 0.
        if not cause and (self.audit.max_tilt>=35. or m['carry_nonfoot_ground_seconds']>=.04):cause='unstable_dribble_training_reset'
        if not cause and self.lost>=.3:cause='lost_control_training_reset'
        if not cause and m['dribble_stage_success']:cause='dribble_stage_success'
        if cause=='dribble_stage_success':reward+=25.
        elif cause in ('fall','illegal_arm_contact','unstable_dribble_training_reset'):reward-=20.
        elif cause in ('throw_in','goal_kick','corner_kick','own_goal','lost_control_training_reset'):reward-=15.
        elif cause=='goal':reward-=5.
        meta=None
        if cause:
            frame=self.frames[self.frame_id]
            meta=dict(termination=cause,verified_success=False,task_success=cause=='dribble_stage_success',scenario='arrival_dribble',
                legal_goal=cause=='goal',source_seed=int(frame['source_seed']),source_time=float(frame['source_time']),
                duration_s=float(p.data.time),frame_id=self.frame_id,full_task_evaluated=False,**m)
        self.previous_target=remaining;self.previous_distance=distance;self.previous_touches=self.audit.touches
        command=self.commander.update(obs,float(p.data.time))
        return command,self.privileged(),float(reward),cause is not None and cause!='collector_limit',cause=='collector_limit',meta


def worker(connection,seeds,unused_cohorts,seconds,unused_focus=False,unused_reward=None,unused_atlas=None,ball_pace=None,state_bank=None):
    try:
        torch.set_num_threads(1);_,frames=load_bank(state_bank)
        envs=[ArrivalDribbleEnv(s,frames,seconds,ball_pace) for s in seeds]
        connection.send(('ready',[e.initial for e in envs]))
        while True:
            command,payload=connection.recv()
            if command=='close':return
            rows=[]
            for e,a in zip(envs,payload):
                obs,priv,reward,term,trunc,meta=e.step(a)
                reset=e.reset() if term or trunc else None
                rows.append((obs,priv,reward,term,trunc,meta,reset,True))
            connection.send(('step',rows))
    except BaseException:
        try:connection.send(('error',traceback.format_exc()))
        except (OSError,EOFError):pass
    finally:connection.close()


def collect(args):
    frames=[];rows=[];expert=None
    for group,cohort in enumerate(args.cohorts):
        for trial in range(args.trials):
            seed=args.seed+group*10000+trial;torch.manual_seed(seed)
            env=MatchEnv(seed,cohort,args.seconds);p=env.player
            if expert is None:
                expert=ActorCritic(p.cfg);expert.load_state_dict(torch.load(CHECKPOINT,map_location='cpu',weights_only=True)['model']);expert.eval()
            policy=CarryPolicy(expert,expert);executed=StartupBlend(policy,.5,.4)
            obs=p.prepared_observation.copy();history=np.repeat(obs[None],50,0);cause=None;found=False
            while not cause:
                with torch.inference_mode():action=executed(torch.from_numpy(obs[None]),torch.from_numpy(history[None]))[0].numpy()
                if policy.just_handed_off:
                    if np.linalg.norm(policy.commander.target-policy.commander.observer.point)<1.5:
                        cause='already_near_carry_target';break
                    frame=capture(env,obs,history,seed)
                    frame.update(carry_history=policy.commander.history.copy(),carry_state=np.str_(json.dumps(policy.commander.snapshot(float(p.data.time)))),source_cohort=np.str_(cohort))
                    frames.append(frame);found=True;break
                obs,cause=env.step(action);history=np.concatenate((obs[None],history[:-1]),0)
            rows.append(dict(seed=seed,cohort=cohort,captured=found,time_s=float(p.data.time),termination=cause))
            print(json.dumps(rows[-1]),flush=True)
    if not frames:raise RuntimeError('No sensed navigation-to-dribble handoffs captured')
    np.savez_compressed(args.output/'states.npz',**{k:np.stack([f[k] for f in frames]) for k in frames[0]})
    write_json(args.output/'manifest.json',dict(stage='arrival_dribble',frames=len(frames),sources=rows,
        selection='Sensor-only handoff: >=1s elapsed, three-frame confirmed ball <=1.25m, age<=0.3s, sensed root speed<1.1m/s, upright>0.85; sensed carry destination >=1.5m away',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),expert_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        previous_dribble_evidence_reset=True,usage='Training/evaluation resets only; no state restore in continuous playback'))
    print('Captured frames:',len(frames),flush=True)


def evaluate(args):
    bank,frames=load_bank(args.state_bank);env=ArrivalDribbleEnv(1,frames,args.seconds)
    policy=ActorCritic(env.env.player.cfg);policy.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True)['model']);policy.eval()
    rows=[]
    for index in range(len(frames)):
        obs,_,history=env.reset(index)
        for _ in range(math.ceil(args.seconds/.02)+1):
            with torch.inference_mode():action=policy(torch.from_numpy(obs[None]),torch.from_numpy(history[None]))[0].numpy()
            obs,_,_,term,trunc,meta=env.step(action);history=env.commander.history.copy()
            if term or trunc:break
        if meta is None:raise RuntimeError('Dribble evaluation did not terminate')
        rows.append(meta);print(meta['source_seed'],index,meta['termination'],round(meta['carry_continuous_m'],3),meta['task_success'],flush=True)
    summary=dict(episodes=len(rows),dribble_stage_successes=sum(r['task_success'] for r in rows),
        controlled_1m=sum(r['carry_continuous_m']>=1. for r in rows),new_touch_episodes=sum(r['carry_new_touches']>=2 for r in rows),
        falls=sum(r['termination']=='fall' for r in rows),unstable_resets=sum(r['termination']=='unstable_dribble_training_reset' for r in rows),
        mean_controlled_m=float(np.mean([r['carry_continuous_m'] for r in rows])),full_football_evaluated=False)
    write_json(args.output/'evaluation.json',dict(checkpoint=str(args.checkpoint),state_bank=str(args.state_bank),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),state_bank_sha256=hashlib.sha256((args.state_bank/'states.npz').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),summary=summary,rows=rows))
    print(json.dumps(summary,indent=2),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('operation',choices=['collect','evaluate'])
    cli.add_argument('--output',type=Path,required=True);cli.add_argument('--state-bank',type=Path)
    cli.add_argument('--checkpoint',type=Path,default=CHECKPOINT);cli.add_argument('--seed',type=int,default=3000021)
    cli.add_argument('--cohorts',nargs='+',default=['dribble','uniform','behind'],choices=['dribble','uniform','behind','sideline','corner'])
    cli.add_argument('--trials',type=int,default=20);cli.add_argument('--seconds',type=float,default=40.)
    args=cli.parse_args()
    if args.trials<1 or not math.isfinite(args.seconds) or args.seconds<=0:cli.error('Positive trials/time required')
    if args.operation=='evaluate' and args.state_bank is None:cli.error('--state-bank required for evaluation')
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    (collect if args.operation=='collect' else evaluate)(args)


if __name__=='__main__':main()
