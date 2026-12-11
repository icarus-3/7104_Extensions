"""Collect actual post-dribble states for a separate rolling-ball shooting drill."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from q1_demo.config import CHECKPOINT
from q1_demo.session import write_json
from q1_demo.startup import StartupBlend
from .environment import MatchEnv
from .tactics import HybridPolicy,shot_quality
from expert.policy import ActorCritic


def capture(env,obs,history,seed):
    p=env.player
    return dict(qpos=p.data.qpos.copy(),qvel=p.data.qvel.copy(),warmstart=p.data.qacc_warmstart.copy(),
        ctrl=p.data.ctrl.copy(),actions=p.actions.copy(),targets=p.targets.copy(),
        observations=obs.copy(),initial_history=history.copy(),runtime_history=p.history.copy(),
        ball_history=p.ball_history.copy(),ball_delay=np.int64(p.ball_delay),
        physics_steps=np.int64(p.physics_steps),control_steps=np.int64(p.control_steps),
        source_time=np.float64(p.data.time),source_seed=np.int64(seed),
        sensor_rng=np.str_(json.dumps(p.rng.bit_generator.state)))


def restore(env,frame,velocity_scale=1.):
    """Training reset only. Never called to change an ongoing game episode."""
    import mujoco
    p=env.player
    p.data.qpos[:]=frame['qpos'];p.data.qvel[:]=frame['qvel']
    p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]*=velocity_scale
    p.data.ctrl[:]=frame['ctrl'];p.data.time=0.
    mujoco.mj_forward(p.model,p.data)
    p.data.qacc_warmstart[:]=frame['warmstart']
    p.actions[:]=frame['actions'];p.targets[:]=frame['targets']
    p.history[:]=frame['runtime_history'];p.ball_history[:]=frame['ball_history']
    p.ball_delay=int(frame['ball_delay']);p.physics_steps=int(frame['physics_steps']);p.control_steps=int(frame['control_steps'])
    p.rng.bit_generator.state=json.loads(str(frame['sensor_rng']))
    p.prepared_observation=frame['observations'].copy()
    env.referee.reset(p.data.qpos[p.ball_addr:p.ball_addr+3])
    env.first_touch=None;env.touch_events=0;env.touching=False;env.last_contact_time=-1.
    env.dribble_m=0.;env.controlled_seconds=0.;env.controlled_anchor=None
    env.min_distance=env.base.ball_distance()
    env.initial_quality=shot_quality(p.data.qpos[p.ball_addr:p.ball_addr+2]);env.best_quality=env.initial_quality
    env.shot_requests=[];env.physical_releases=[];env.contact_segment=None;env.foot_contact_events=[]
    env.previous_ball_velocity=p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2].copy()
    env.previous_ball=p.data.qpos[p.ball_addr:p.ball_addr+2].copy();env.pending_end=None
    return frame['observations'].copy(),frame['initial_history'].copy()


def load_bank(folder):
    metadata=json.loads((Path(folder)/'manifest.json').read_text(encoding='utf-8'))
    with np.load(Path(folder)/'states.npz',allow_pickle=False) as archive:
        # Decompress each column once; repeated archive[k] loads the entire
        # compressed history array again for every individual frame.
        columns={k:archive[k] for k in archive.files}
        frames=[{k:values[i].copy() for k,values in columns.items()} for i in range(metadata['frames'])]
    if not frames:raise ValueError('No rolling-ball states in bank')
    return metadata,frames


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint',type=Path,required=True);cli.add_argument('--atlas',type=Path,required=True)
    cli.add_argument('--seed',type=int,required=True);cli.add_argument('--trials',type=int,default=12)
    cli.add_argument('--stage',choices=['shoot','search'],default='shoot')
    cli.add_argument('--seconds',type=float,default=35.);cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args();args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    atlas=json.loads(args.atlas.read_text(encoding='utf-8'));frames=[];rows=[]
    expert=dribbler=None
    for seed in range(args.seed,args.seed+args.trials):
        torch.manual_seed(seed);env=MatchEnv(seed,'behind' if args.stage=='search' else 'dribble',args.seconds);p=env.player
        if expert is None:
            expert=ActorCritic(p.cfg);expert.load_state_dict(torch.load(CHECKPOINT,map_location='cpu',weights_only=True)['model']);expert.eval()
            dribbler=ActorCritic(p.cfg);dribbler.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True)['model']);dribbler.eval()
        hybrid=HybridPolicy(dribbler,expert,atlas)
        policy=StartupBlend(hybrid,.5,.4)
        obs=p.prepared_observation.copy();history=np.repeat(obs[None],50,0);last_saved=-1.;count=0
        for _ in range(math.ceil(args.seconds/.02)):
            quality=shot_quality(p.data.qpos[p.ball_addr:p.ball_addr+2])
            distance=env.base.ball_distance();speed=np.linalg.norm(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2])
            contact=any(c.dist<=0 and c.efc_address>=0 and env.base.ball_geom in c.geom and
                int(c.geom[0] if c.geom[1]==env.base.ball_geom else c.geom[1]) in env.base.foot_geoms for c in p.data.contact)
            yaw=np.arctan2(obs[12],obs[11]);ball=p.data.qpos[p.ball_addr:p.ball_addr+2]
            angle=math.atan2(-ball[1],7-ball[0])-yaw
            aligned=abs(math.atan2(math.sin(angle),math.cos(angle)))<1.
            eligible=quality>=.2 and .3<=distance<=1.5 and .05<=speed<=.8 and aligned
            if args.stage=='search':
                v=p.model.jnt_dofadr[p.root_joint]
                eligible=(p.data.time>=2. and distance>1.5 and obs[8]<.5 and hybrid.last_decision is not None and
                    hybrid.last_decision.phase=='SEARCH' and np.linalg.norm(p.data.qvel[v:v+2])<.15)
            if eligible and p.data.qpos[p.root_addr+2]>.3 and not contact and p.data.time-last_saved>=.4:
                frames.append(capture(env,obs,history,seed));last_saved=float(p.data.time);count+=1
            with torch.inference_mode():action=policy(torch.from_numpy(obs[None]),torch.from_numpy(history[None]))[0].numpy()
            obs,cause=env.step(action);history=np.concatenate((obs[None],history[:-1]),0)
            if cause:break
        rows.append(dict(seed=seed,frames=count));print(seed,count,flush=True)
    if not frames:raise RuntimeError('No eligible states for '+args.stage)
    np.savez_compressed(args.output/'states.npz',**{k:np.stack([f[k] for f in frames]) for k in frames[0]})
    write_json(args.output/'manifest.json',dict(frames=len(frames),sources=rows,
        checkpoint=str(args.checkpoint),checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        stage=args.stage,
        selection=('actual slow/stalled unseen-ball states after2s, root speed<0.15m/s, ball distance>1.5m' if args.stage=='search' else
            'actual post-dribble poses, ball rolling 0.05..0.8m/s, distance0.3..1.5m, no active ball contact, geometric quality>=0.2'),
        previous_dribble_evidence_reset=True,usage='separate skill-stage initialization, not full-task success evidence',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print('Frames:',len(frames))


if __name__=='__main__':main()
