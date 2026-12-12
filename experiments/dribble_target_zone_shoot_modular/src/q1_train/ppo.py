"""PPO from the existing expert. CPU physics workers, batched CUDA policy updates."""
import argparse
import copy
from datetime import datetime
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import signal
import sys
import time
import uuid

import numpy as np
import torch
from torch import nn
import yaml

from q1_demo.config import CHECKPOINT, ROOT, COMMIT
from q1_demo.session import write_json
from q1_train.environment import worker
from expert.policy import ActorCritic


def advantages(rewards, values, next_values, terminated, done, gamma=.99, lam=.95):
    """Truncations bootstrap terminal observations but never the next episode."""
    result = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma*next_values[t]*(~terminated[t]) - values[t]
        carry = delta + gamma*lam*(~done[t])*carry
        result[t] = carry
    return result, result + values


def clipped_policy_loss(new_logp, old_logp, advantage, epsilon=.2):
    ratio = (new_logp-old_logp).exp()
    return -torch.minimum(ratio*advantage, ratio.clamp(1-epsilon,1+epsilon)*advantage).mean()


class VectorPhysics:
    def __init__(self, workers, per_worker, seed, seconds, focus=False, reward_version='legacy',shot_atlas=None,ball_pace=None,state_bank=None):
        self.connections, self.processes = [], []
        ctx = mp.get_context('spawn')
        # Explicitly train static starts; preserve some original distribution.
        curriculum = ['front','left','right','behind','front','left','right','easy',
                      'front','left','right','behind','seeded','seeded','easy','front']
        if focus: curriculum=['near']*12+['seeded']*4
        worker_fn=worker
        if reward_version in ('controlled-dribble','dribble-sequence'):
            from q1_task.training import worker as worker_fn
            curriculum=['dribble']*12+['uniform']*4
        if reward_version=='rolling-shot':
            from q1_task.rolling_shot import worker as worker_fn
            curriculum=['rolling_shot']*16
        if reward_version=='visual-search':
            from q1_task.visual_search import worker as worker_fn
            curriculum=['visual_search']*16
        if reward_version=='arrival-dribble':
            from q1_task.dribble import worker as worker_fn
            curriculum=['arrival_dribble']*16
        try:
            for w in range(workers):
                parent, child = ctx.Pipe()
                indices = list(range(w*per_worker,(w+1)*per_worker))
                arguments=(child,[seed+i*997 for i in indices],
                                [curriculum[i%len(curriculum)] for i in indices],seconds,focus,reward_version)
                if reward_version in ('controlled-dribble','dribble-sequence','rolling-shot','visual-search','arrival-dribble'):arguments+=(shot_atlas,ball_pace)
                if reward_version in ('rolling-shot','visual-search','arrival-dribble'):arguments+=(state_bank,)
                p = ctx.Process(target=worker_fn,args=arguments,daemon=True)
                p.start()
                child.close()
                self.connections.append(parent)
                self.processes.append(p)
            rows = sum([self.receive(c) for c in self.connections], [])
            self.initial = np.stack([x[0] for x in rows]), np.stack([x[1] for x in rows])
            self.initial_history=np.stack([x[2] for x in rows]) if all(len(x)>2 for x in rows) else None
        except BaseException:
            self.close()
            raise

    @staticmethod
    def receive(c):
        if not c.poll(180):
            raise TimeoutError('Physics worker did not respond within 180 seconds')
        kind, value = c.recv()
        if kind == 'error':
            raise RuntimeError(value)
        return value

    def step(self, actions):
        for c,chunk in zip(self.connections,np.array_split(actions,len(self.connections))):
            c.send(('step',chunk))
        return sum([self.receive(c) for c in self.connections], [])

    def close(self):
        for c in self.connections:
            try:
                c.send(('close',None))
            except (OSError,EOFError):
                pass
        for p in self.processes:
            p.join(3)
            if p.is_alive():
                p.terminate()
                p.join(3)
        for c in self.connections:
            c.close()


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--iterations',type=int,default=50)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--envs-per-worker',type=int,default=4)
    cli.add_argument('--horizon',type=int,default=128)
    cli.add_argument('--epochs',type=int,default=4)
    cli.add_argument('--minibatch',type=int,default=512)
    cli.add_argument('--seconds',type=float,default=30.)
    cli.add_argument('--focus-near',action='store_true',help='75% static near-ball practice, 25% original spawns')
    cli.add_argument('--reward-version',choices=['legacy','directional','controlled-dribble','dribble-sequence','rolling-shot','visual-search','arrival-dribble'],default='legacy')
    cli.add_argument('--state-bank',type=Path,help='Real post-dribble initial states for rolling-shot skill training')
    cli.add_argument('--shot-atlas',type=Path)
    cli.add_argument('--dribble-pace',type=float,help='Optional ball pace cap matched to robot forward speed (reward only)')
    cli.add_argument('--gamma',type=float,default=.99)
    cli.add_argument('--gae-lambda',type=float,default=.95)
    cli.add_argument('--actor-lr',type=float,default=3e-6)
    cli.add_argument('--critic-lr',type=float,default=3e-4)
    cli.add_argument('--anchor-weight',type=float,default=0.)
    cli.add_argument('--initial-std',type=float,default=.035)
    cli.add_argument('--target-kl',type=float,default=.02)
    cli.add_argument('--seed',type=int,default=310000)
    checkpoints=cli.add_mutually_exclusive_group()
    checkpoints.add_argument('--resume',type=Path)
    checkpoints.add_argument('--init-checkpoint',type=Path,help='Initialize policy weights only; reset critic and optimizers')
    cli.add_argument('--device',default='cuda')
    cli.add_argument('--output',type=Path)
    cli.add_argument('--save-every',type=int,default=10)
    return cli


def train(args):
    if min(args.iterations,args.workers,args.envs_per_worker,args.horizon,args.epochs,args.minibatch,args.save_every) < 1:
        raise ValueError('Counts must be positive')
    if not all(np.isfinite(x) and x>0 for x in (args.seconds,args.actor_lr,args.critic_lr,args.initial_std,args.target_kl)):
        raise ValueError('Training scales must be finite and positive')
    if not np.isfinite(args.anchor_weight) or args.anchor_weight < 0:
        raise ValueError('Anchor weight must be finite and nonnegative')
    if not (0<args.gamma<=1 and 0<args.gae_lambda<=1):
        raise ValueError('Gamma and GAE lambda must be in (0,1]')
    if args.dribble_pace is not None and (not np.isfinite(args.dribble_pace) or args.dribble_pace<.1):
        raise ValueError('Dribble pace must be finite and >=0.1 m/s')
    if args.reward_version in ('rolling-shot','visual-search','arrival-dribble') and args.state_bank is None:
        raise ValueError('Skill training requires --state-bank')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        # is_available alone does not test architecture compatibility.
        probe = torch.randn(128,128,device=device)
        (probe@probe).sum().item()
    folder = args.output or ROOT/'training_runs'/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-ppo-'+uuid.uuid4().hex[:6])
    folder.mkdir(parents=True,exist_ok=False)
    cfg = yaml.safe_load((ROOT/'vendor/expert/configs/Q1.yaml').read_text(encoding='utf-8'))
    policy = ActorCritic(cfg).to(device)
    initial_checkpoint=args.resume or args.init_checkpoint or CHECKPOINT
    saved = torch.load(initial_checkpoint,map_location=device,weights_only=True)
    policy.load_state_dict(saved['model'],strict=True)
    # Keep history encoding fixed during the pilot; train actor and exploration.
    policy.requires_grad_(False)
    policy.actor.requires_grad_(True)
    policy.logstd.requires_grad_(True)
    if not args.resume:
        with torch.no_grad():
            policy.logstd.fill_(float(np.log(args.initial_std)))
    teacher = ActorCritic(cfg).to(device)
    teacher.load_state_dict(torch.load(CHECKPOINT,map_location=device,weights_only=True)['model'])
    teacher.requires_grad_(False)
    value = nn.Sequential(nn.Linear(151,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,1)).to(device)
    nn.init.zeros_(value[-1].weight)
    nn.init.zeros_(value[-1].bias)
    actor_params = [*policy.actor.parameters(),policy.logstd]
    actor_opt = torch.optim.Adam(actor_params,lr=args.actor_lr)
    value_opt = torch.optim.Adam(value.parameters(),lr=args.critic_lr)
    start_steps = 0
    if args.resume and 'ppo_value' in saved:
        value.load_state_dict(saved['ppo_value'])
        actor_opt.load_state_dict(saved['actor_optimizer'])
        value_opt.load_state_dict(saved['value_optimizer'])
        for group in actor_opt.param_groups: group['lr'] = args.actor_lr
        for group in value_opt.param_groups: group['lr'] = args.critic_lr
        start_steps = saved['training']['total_steps']
    manifest = dict(algorithm='PPO',status='running',config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                    source_commit=COMMIT,teacher_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
                    initial_checkpoint=str(initial_checkpoint.resolve()),
                    initial_checkpoint_sha256=hashlib.sha256(initial_checkpoint.read_bytes()).hexdigest(),
                    torch=torch.__version__,cuda=torch.version.cuda,
                    device=torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',
                    physics='native MuJoCo CPU',frozen_encoder=True,policy_input='79 sensors + 50 causal frames',
                    critic_only_privileged_inputs=True,training_seed=args.seed,
                    policy_input_mode={'arrival-dribble':'arrival_dribbler','visual-search':'visual_search_skill','rolling-shot':'rolling_ball_shooter',
                        'controlled-dribble':'local_waypoint_dribbler','dribble-sequence':'local_waypoint_dribbler'}.get(args.reward_version,'original_expert'),
                    evaluation_seeds='Defined by evaluation run; training never selects on test episodes',
                    code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                 list((ROOT/'q1_train').glob('*.py'))+
                                 (list((ROOT/'q1_task').glob('*.py')) if args.reward_version in ('controlled-dribble','dribble-sequence','rolling-shot','visual-search','arrival-dribble') else [])+
                                 [ROOT/'q1_demo/session.py']})
    write_json(folder/'run.json',manifest)
    for name in manifest['code_sha256']:
        destination=folder/'source'/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes((ROOT/name).read_bytes())
    (folder/'config_snapshot.yaml').write_bytes((ROOT/'vendor/expert/configs/Q1.yaml').read_bytes())
    if args.shot_atlas:
        (folder/'shooting-atlas.json').write_bytes(args.shot_atlas.read_bytes())
    if args.state_bank:
        (folder/'state-bank-manifest.json').write_bytes((args.state_bank/'manifest.json').read_bytes())
        manifest['state_bank_sha256']=hashlib.sha256((args.state_bank/'states.npz').read_bytes()).hexdigest()
        write_json(folder/'run.json',manifest)
    stop = [False]
    previous = signal.signal(signal.SIGINT,lambda *_: stop.__setitem__(0,True))
    physics = None
    iteration = 0
    started = time.perf_counter()
    total = start_steps
    def save(name):
        training = dict(algorithm='PPO',total_steps=total,iteration=iteration,anchor_weight=args.anchor_weight,
                        policy_input_mode=manifest['policy_input_mode'],
                        reward_version=args.reward_version,dribble_pace=args.dribble_pace,
                        frozen_encoder=True,teacher_sha256=manifest['teacher_sha256'],run_dir=str(folder))
        path=folder/name
        temporary=path.with_suffix('.tmp')
        torch.save(dict(model=policy.state_dict(),ppo_value=value.state_dict(),training=training,
                        actor_optimizer=actor_opt.state_dict(),value_optimizer=value_opt.state_dict()),temporary)
        temporary.replace(path)
    def tensor(x): return torch.as_tensor(np.asarray(x),device=device,dtype=torch.float32)
    def features(obs,hist):
        with torch.no_grad():
            return torch.cat((obs,policy.encoder(hist.flatten(1))),dim=-1)
    try:
        physics=VectorPhysics(args.workers,args.envs_per_worker,args.seed,args.seconds,args.focus_near,args.reward_version,args.shot_atlas,args.dribble_pace,args.state_bank)
        o,v=physics.initial
        obs,priv=tensor(o),tensor(v)
        histories=tensor(physics.initial_history) if physics.initial_history is not None else obs[:,None].repeat(1,50,1)
        feat=features(obs,histories)
        n=len(obs)
        print('Training output:',folder,flush=True)
        for iteration in range(1,args.iterations+1):
            buffer={k:[] for k in ['features','priv','action','logp','value','next_value','reward','terminated','done','actor_mask']}
            episodes=[]
            for _ in range(args.horizon):
                with torch.no_grad():
                    mean=policy.actor(feat)
                    dist=torch.distributions.Normal(mean,policy.logstd.exp().expand_as(mean))
                    raw=dist.sample()
                    logp=dist.log_prob(raw).sum(-1)
                    val=value(torch.cat((feat,priv),-1)).squeeze(-1)
                rows=physics.step(raw.cpu().numpy())
                next_obs=tensor([r[0] for r in rows])
                next_priv=tensor([r[1] for r in rows])
                reward=tensor([r[2] for r in rows])
                term=torch.tensor([r[3] for r in rows],device=device,dtype=torch.bool)
                done=torch.tensor([r[3] or r[4] for r in rows],device=device,dtype=torch.bool)
                actor_mask=torch.tensor([r[7] if len(r)>7 else True for r in rows],device=device,dtype=torch.bool)
                next_hist=torch.cat((next_obs[:,None],histories[:,:-1]),1)
                next_feat=features(next_obs,next_hist)
                with torch.no_grad():
                    next_val=value(torch.cat((next_feat,next_priv),-1)).squeeze(-1)
                for key,item in zip(buffer,(feat,priv,raw,logp,val,next_val,reward,term,done,actor_mask)):
                    buffer[key].append(item)
                # No in-place edits of tensors already retained by the rollout.
                feat,priv,histories=next_feat.clone(),next_priv.clone(),next_hist
                for i,r in enumerate(rows):
                    if r[5]:
                        episodes.append(r[5])
                        ro,rp,*reset_history=r[6]
                        histories[i]=tensor(reset_history[0]) if reset_history else tensor(ro)[None].repeat(50,1)
                        priv[i]=tensor(rp)
                        feat[i]=features(tensor(ro)[None],histories[i:i+1])[0]
                total+=n
            b={k:torch.stack(v) for k,v in buffer.items()}
            adv,returns=advantages(b['reward'],b['value'],b['next_value'],b['terminated'],b['done'],args.gamma,args.gae_lambda)
            valid_adv=adv[b['actor_mask']]
            adv=(adv-valid_adv.mean())/(valid_adv.std(unbiased=False)+1e-8) if len(valid_adv) else torch.zeros_like(adv)
            flat={k:v.flatten(0,1) for k,v in b.items()}
            adv,returns=adv.flatten(),returns.flatten()
            count=len(adv)
            kls=[]
            clipped=[]
            losses=[]
            anchor_losses=[]
            stop_actor=False
            for _ in range(args.epochs):
                for indices in torch.randperm(count,device=device).split(args.minibatch):
                    f=flat['features'][indices]
                    mean=policy.actor(f)
                    dist=torch.distributions.Normal(mean,policy.logstd.exp().expand_as(mean))
                    new_logp=dist.log_prob(flat['action'][indices]).sum(-1)
                    logratio=new_logp-flat['logp'][indices]
                    mask=flat['actor_mask'][indices]
                    kl=((logratio[mask].exp()-1)-logratio[mask]).mean() if mask.any() else logratio.sum()*0
                    kls.append(float(kl.detach()))
                    if mask.any():clipped.append(float(((logratio[mask].exp()-1).abs()>.2).float().mean().detach()))
                    if kl.detach()>args.target_kl:
                        stop_actor=True
                    if not stop_actor and mask.any():
                        loss=clipped_policy_loss(new_logp[mask],flat['logp'][indices][mask],adv[indices][mask])
                        anchor=(mean[mask]-teacher.actor(f)[mask]).square().mean() if args.anchor_weight else mean.sum()*0
                        actor_loss=loss+args.anchor_weight*anchor
                        actor_opt.zero_grad(set_to_none=True)
                        actor_loss.backward()
                        torch.nn.utils.clip_grad_norm_(actor_params,.5)
                        actor_opt.step()
                        with torch.no_grad(): policy.logstd.clamp_(-4.6,-2.)
                        anchor_losses.append(float(anchor.detach()))
                    prediction=value(torch.cat((f,flat['priv'][indices]),-1)).squeeze(-1)
                    vloss=.5*(prediction-returns[indices]).square().mean()
                    value_opt.zero_grad(set_to_none=True)
                    vloss.backward()
                    torch.nn.utils.clip_grad_norm_(value.parameters(),1.)
                    value_opt.step()
                    losses.append(float(vloss.detach()))
            metrics=dict(iteration=iteration,total_steps=total,elapsed_s=time.perf_counter()-started,
                         samples_per_second=(total-start_steps)/(time.perf_counter()-started),
                         approx_kl=float(np.mean(kls)),clip_fraction=float(np.mean(clipped)) if clipped else 0.,
                         actor_controlled_steps=int(b['actor_mask'].sum()),
                         value_loss=float(np.mean(losses)),actor_update_stopped_by_kl=stop_actor,
                         anchor_loss=float(np.mean(anchor_losses)) if anchor_losses else 0.,
                         mean_reward=float(b['reward'].mean()),action_std=float(policy.logstd.exp().mean().detach()),
                         completed_episodes=len(episodes),goals=sum(e['verified_success'] for e in episodes),
                         task_successes=sum(e.get('task_success',e['verified_success']) for e in episodes),
                         legal_goals=sum(e.get('legal_goal',False) for e in episodes),
                         new_kick_episodes=sum(e.get('new_confirmed_kicks',0)>0 for e in episodes),
                         falls=sum(e['termination']=='fall' for e in episodes))
            if not all(np.isfinite(v) for v in metrics.values() if isinstance(v,(int,float))):
                raise FloatingPointError('Nonfinite PPO metrics')
            with (folder/'metrics.jsonl').open('a',encoding='utf-8') as stream: stream.write(json.dumps(metrics)+'\n')
            with (folder/'episodes.jsonl').open('a',encoding='utf-8') as stream:
                for e in episodes: stream.write(json.dumps(dict(iteration=iteration,**e))+'\n')
            if iteration%5==0 or iteration==1:
                print(json.dumps(metrics),flush=True)
            if iteration%args.save_every==0:
                save(f'iteration-{iteration:04d}.pth')
            if stop[0]: break
        save('last.pth')
        manifest.update(status='interrupted' if stop[0] else 'completed',total_steps=total,
                        iterations_completed=iteration,elapsed_s=time.perf_counter()-started,
                        peak_cuda_memory_mb=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0.)
    except BaseException as exc:
        manifest.update(status='error',error=str(exc),total_steps=total)
        raise
    finally:
        if physics is not None: physics.close()
        signal.signal(signal.SIGINT,previous)
        write_json(folder/'run.json',manifest)
    print('Saved:',folder/'last.pth',flush=True)
    return 130 if stop[0] else 0


def main():
    return train(parser().parse_args())


if __name__=='__main__':
    raise SystemExit(main())
