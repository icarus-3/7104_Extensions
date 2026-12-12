"""Learn physical search turns from real stalled states with causal sensor history."""
import argparse,hashlib,json,math,traceback
from pathlib import Path
import numpy as np
import torch
from q1_demo.config import CHECKPOINT
from q1_demo.session import write_json
from .rolling_shot import ShootingEnv
from .shot_states import load_bank
from expert.policy import ActorCritic
from expert.runtime import quat_mul,quat_rotate_inverse


def camera_sees_ball(player):
    camera=player.data.sensor('camera_orientation').data[[1,2,3,0]]
    relative=quat_rotate_inverse(quat_mul(camera,[.5]*4),
        player.data.qpos[player.ball_addr:player.ball_addr+3]-player.data.sensor('camera_position').data)
    h,v=np.deg2rad(player.cfg['asset']['camera_fov'])/2
    return bool(relative[2]>0 and abs(math.atan2(relative[0],relative[2]))<h and abs(math.atan2(relative[1],relative[2]))<v)


class SearchEnv(ShootingEnv):
    def reset(self,index=None):
        obs,priv,history=super().reset(index)
        self.previous_yaw=math.atan2(float(obs[12]),float(obs[11]))
        self.covered={self.sector(self.previous_yaw)};self.seen_frames=0
        return obs,priv,history

    @staticmethod
    def sector(yaw):return int(((yaw+math.pi)%(2*math.pi))/(2*math.pi)*24)%24

    def step(self,action):
        p=self.env.player;previous=p.actions.copy()
        obs,cause=self.env.step(action)
        yaw=math.atan2(float(obs[12]),float(obs[11]))
        delta=math.atan2(math.sin(yaw-self.previous_yaw),math.cos(yaw-self.previous_yaw))
        sector=self.sector(yaw);new_sector=sector not in self.covered;self.covered.add(sector)
        # Reward measured physical turning/coverage, not a SEARCH label. Privileged
        # geometry verifies a real camera sighting; it never enters the actor.
        reward=.5*float(np.clip(delta,-.03,.03))+.3*new_sector-.001
        reward-=.02*max(0.,1.+float(obs[2]))+.01*float(np.square(p.actions-previous).mean())
        reward-=.005*max(0.,abs(delta)/.02-1.2)**2
        seen=bool(obs[8]>.5 and camera_sees_ball(p))
        self.seen_frames=self.seen_frames+1 if seen else 0
        success=self.seen_frames>=3 and cause is None
        if success:cause='visual_search_success';reward+=20.
        elif cause in ('fall','illegal_arm_contact'):reward-=20.
        elif cause=='collector_limit':reward-=3.
        elif cause:reward-=12.
        meta=None
        if cause:
            meta=dict(termination=cause,scenario='visual_search',verified_success=False,task_success=success,
                visual_search_success=success,covered_yaw_sectors=len(self.covered),
                source_seed=int(self.frame['source_seed']),source_time=float(self.frame['source_time']),
                duration_s=float(p.data.time),frame_id=self.frame_id,full_task_evaluated=False)
        self.previous_yaw=yaw
        return obs,self.privileged(),float(reward),cause is not None and cause!='collector_limit',cause=='collector_limit',meta


def worker(connection,seeds,unused_cohorts,seconds,unused_focus=False,unused_reward=None,unused_atlas=None,unused_pace=None,state_bank=None):
    try:
        torch.set_num_threads(1);_,frames=load_bank(state_bank)
        envs=[SearchEnv(s,frames,seconds) for s in seeds]
        connection.send(('ready',[e.initial for e in envs]))
        while True:
            command,payload=connection.recv()
            if command=='close':return
            rows=[]
            for env,action in zip(envs,payload):
                obs,priv,reward,term,trunc,meta=env.step(action)
                reset=env.reset() if term or trunc else None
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
    if args.max_per_source<1 or not np.isfinite(args.seconds) or args.seconds<=0:raise ValueError('Positive counts/time required')
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    _,frames=load_bank(args.state_bank);selected=[]
    for seed in sorted({int(f['source_seed']) for f in frames}):
        indices=[i for i,f in enumerate(frames) if int(f['source_seed'])==seed]
        selected.extend(indices[i] for i in np.linspace(0,len(indices)-1,min(len(indices),args.max_per_source),dtype=int))
    env=SearchEnv(1,frames,args.seconds);policy=ActorCritic(env.env.player.cfg)
    policy.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True)['model']);policy.eval();rows=[]
    for index in selected:
        obs,_,history=env.reset(index);meta=None
        for _ in range(int(np.ceil(args.seconds/.02))+1):
            with torch.inference_mode():action=policy(torch.from_numpy(obs[None]),torch.from_numpy(history[None]))[0].numpy()
            obs,_,_,term,trunc,meta=env.step(action);history=np.concatenate((obs[None],history[:-1]),0)
            if term or trunc:break
        if meta is None:raise RuntimeError('Search evaluation did not terminate')
        rows.append(meta);print(meta['source_seed'],index,meta['termination'],meta['covered_yaw_sectors'],flush=True)
    summary=dict(episodes=len(rows),visual_search_successes=sum(r['task_success'] for r in rows),
        falls=sum(r['termination']=='fall' for r in rows),mean_covered_sectors=float(np.mean([r['covered_yaw_sectors'] for r in rows])),full_task_evaluated=False)
    write_json(args.output/'evaluation.json',dict(checkpoint=str(args.checkpoint),state_bank=str(args.state_bank),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        state_bank_sha256=hashlib.sha256((args.state_bank/'states.npz').read_bytes()).hexdigest(),summary=summary,rows=rows))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
