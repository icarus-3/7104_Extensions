"""Train/evaluate a new physical kick from real post-dribble rolling-ball states."""
import argparse,hashlib,json,traceback
from pathlib import Path
import numpy as np
import torch
from q1_demo.config import CHECKPOINT
from q1_demo.session import write_json
from .environment import MatchEnv
from .shot_states import load_bank,restore
from .shot_audit import confirmed_kick
from expert.policy import ActorCritic


class ShootingEnv:
    def __init__(self,seed,frames,seconds=20,aim_weight=0.):
        self.env=MatchEnv(seed,'dribble',seconds)
        self.frames=frames;self.rng=np.random.default_rng(seed);self.seconds=seconds
        self.aim_weight=aim_weight
        self.initial=self.reset()

    def privileged(self):
        p=self.env.player
        relative=p.data.qpos[p.ball_addr:p.ball_addr+2]-p.data.qpos[p.root_addr:p.root_addr+2]
        v=p.model.jnt_dofadr[p.root_joint]
        direction=relative/max(np.linalg.norm(relative),1e-9)
        kicked=any(confirmed_kick(r) for r in self.env.physical_releases)
        return np.asarray([*(relative/3),*(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]/2),
            float(direction@p.data.qvel[v:v+2]),p.data.qpos[p.root_addr+2],float(kicked),
            max(0.,1-p.data.time/self.seconds)],dtype=np.float32)

    def reset(self,index=None):
        self.frame_id=int(self.rng.integers(len(self.frames))) if index is None else int(index)
        self.frame=self.frames[self.frame_id]
        obs,history=restore(self.env,self.frame)
        self.prev_distance=self.env.base.ball_distance();self.prev_goal=self.env.base.goal_distance()
        self.release_count=0;self.touched=False;self.aim_scored=False
        return obs,self.privileged(),history

    def step(self,action):
        p=self.env.player;previous=p.actions.copy()
        obs,cause=self.env.step(action)
        distance=self.env.base.ball_distance();goal=self.env.base.goal_distance()
        kicks=[r for r in self.env.physical_releases if confirmed_kick(r)]
        reward=3.*float(np.clip(self.prev_distance-distance,-.1,.1))
        reward+=.02*(.1-2.*max(0.,1.+float(obs[2])))
        reward-=.02*float(np.square(p.actions-previous).mean())
        if self.env.first_touch is not None and not self.touched:reward+=1.;self.touched=True
        for release in self.env.physical_releases[self.release_count:]:
            if confirmed_kick(release):
                reward+=8.+3.*min(release['goalward_speed_gain'],1.)
                if self.aim_weight and not self.aim_scored:
                    projected=release['straight_line_y_at_goal_plane_m']
                    field=self.env.referee.field
                    clearance=field.goal_half_width-field.ball_radius
                    alignment=-1. if projected is None else 2.*np.exp(-np.square(projected/clearance))-1.
                    pace=min(release['goalward_speed']/1.2,1.)
                    reward+=self.aim_weight*float(alignment)*pace
                    self.aim_scored=True
        self.release_count=len(self.env.physical_releases)
        if kicks:reward+=5.*float(np.clip(self.prev_goal-goal,-.15,.15))
        success=cause=='goal' and bool(kicks)
        if cause=='goal':reward+=30. if success else -15.
        elif cause in ('fall','illegal_arm_contact'):reward-=20.
        elif cause in ('throw_in','goal_kick','corner_kick','own_goal'):reward-=12.
        elif cause=='collector_limit' and not kicks:reward-=5.
        meta=None
        if cause:
            meta=dict(termination=cause,scenario='rolling_shot',verified_success=False,task_success=success,
                legal_goal=cause=='goal',new_confirmed_kicks=len(kicks),new_foot_contacts=self.env.touch_events,
                source_seed=int(self.frame['source_seed']),source_time=float(self.frame['source_time']),
                duration_s=float(p.data.time),frame_id=self.frame_id,full_task_evaluated=False,
                physical_release_audit=self.env.physical_releases)
        self.prev_distance=distance;self.prev_goal=goal
        return obs,self.privileged(),float(reward),cause is not None and cause!='collector_limit',cause=='collector_limit',meta


def worker(connection,seeds,unused_cohorts,seconds,unused_focus=False,unused_reward=None,unused_atlas=None,unused_pace=None,state_bank=None):
    try:
        torch.set_num_threads(1)
        _,frames=load_bank(state_bank)
        envs=[ShootingEnv(s,frames,seconds) for s in seeds]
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


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--state-bank',type=Path,required=True);cli.add_argument('--checkpoint',type=Path,default=CHECKPOINT)
    cli.add_argument('--output',type=Path,required=True);cli.add_argument('--seconds',type=float,default=20.)
    cli.add_argument('--max-per-source',type=int,default=2)
    args=cli.parse_args()
    if args.max_per_source<1 or not np.isfinite(args.seconds) or args.seconds<=0:
        raise ValueError('Positive evaluation counts and time required')
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    bank,frames=load_bank(args.state_bank)
    selected=[]
    for seed in sorted({int(f['source_seed']) for f in frames}):
        indices=[i for i,f in enumerate(frames) if int(f['source_seed'])==seed]
        selected.extend(indices[i] for i in np.linspace(0,len(indices)-1,min(len(indices),args.max_per_source),dtype=int))
    env=ShootingEnv(1,frames,args.seconds);policy=ActorCritic(env.env.player.cfg)
    policy.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True)['model']);policy.eval()
    rows=[]
    for index in selected:
        obs,_,history=env.reset(index)
        for _ in range(int(np.ceil(args.seconds/.02))+1):
            with torch.inference_mode():action=policy(torch.from_numpy(obs[None]),torch.from_numpy(history[None]))[0].numpy()
            obs,_,_,term,trunc,meta=env.step(action)
            history=np.concatenate((obs[None],history[:-1]),0)
            if term or trunc:break
        if meta is None:raise RuntimeError('Rolling-shot evaluation did not terminate')
        rows.append(meta)
        print(meta['source_seed'],index,meta['termination'],meta['new_confirmed_kicks'],meta['task_success'],flush=True)
    summary=dict(episodes=len(rows),new_kick_episodes=sum(r['new_confirmed_kicks']>0 for r in rows),
        legal_goals=sum(r['legal_goal'] for r in rows),new_kick_then_goal=sum(r['task_success'] for r in rows),
        full_dribble_task_evaluated=False)
    write_json(args.output/'evaluation.json',dict(checkpoint=str(args.checkpoint),state_bank=str(args.state_bank),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        state_bank_sha256=hashlib.sha256((args.state_bank/'states.npz').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_seeds=sorted({r['source_seed'] for r in rows}),summary=summary,rows=rows))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
