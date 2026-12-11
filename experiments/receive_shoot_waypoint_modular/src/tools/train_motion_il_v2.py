"""Standalone reference-tracking IL pilot: bounded residual PD + PPO feedback.

This is a privileged XY-feedback ablation, not soccer BC or AMP. Native MuJoCo physics
runs on CPU; policy inference/updates run on --device. No root forcing after
reset. Its reference-conditioned policy is NOT a StudentPlayback soccer actor.
"""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'shared/supermimic'))
import mujoco
import numpy as np
import torch
from torch import nn
from expert.runtime import SoccerPlayer, quat_rotate, quat_rotate_inverse, quat_mul

FORMAT = 'q1_reference_feedback_xy_v2'
OBS_DIM = 102
OBS_CONTRACT = 'gravity3+gyro3+joint_offset22+joint_velocity22+last_executed22+reference_joint_delta22+phase2+relative_reference_quaternion_xyzw4+body_frame_reference_xy_error2'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


class ZeroPolicy(nn.Module):
    def forward(self, obs, history):
        return torch.zeros((len(obs), 22), device=obs.device)


def tracking_observation(sim, row, frame, frame_count, target_xy, last_action, position_feedback):
    data, a = sim.data, sim.root_addr
    q = data.qpos[a+3:a+7][[1,2,3,0]]
    relative = quat_mul(np.r_[-q[:3],q[3]], row[3:7])
    if relative[3] < 0:
        relative = -relative
    phase = 2*np.pi*frame/(frame_count-1)
    delta = np.r_[target_xy-data.qpos[a:a+2],0.]
    position_error = np.clip(quat_rotate_inverse(q,delta)[:2]/.30,-5,5) if position_feedback else np.zeros(2)
    obs = np.concatenate((
        quat_rotate_inverse(q, np.array([0.,0.,-1.])),
        data.sensor('angular-velocity').data,
        data.qpos[sim.pos_addrs]-sim.default_pos,
        data.qvel[sim.vel_addrs]*.1,
        last_action,
        np.clip((row[13:35]-data.qpos[sim.pos_addrs])/sim.action_scale,-3,3),
        [np.sin(phase),np.cos(phase)],relative,position_error,
    )).astype(np.float32)
    if obs.shape != (OBS_DIM,) or not np.isfinite(obs).all():
        raise FloatingPointError('Invalid tracking observation')
    return obs


class MotionEnv:
    def __init__(self, path, seed, residual_scale=.25, random_start=True, jitter=.005, position_feedback=True):
        self.path = Path(path)
        self.position_feedback = position_feedback
        self.sim = SoccerPlayer(seed=seed, reset_mode='default', training_spawns=False, policy=ZeroPolicy())
        sim = self.sim
        with self.path.open() as stream:
            header = stream.readline().strip().split(',')
        names = sim.cfg['asset']['dof_names']
        expected = ['x','y','z','qx','qy','qz','qw','v_x','v_y','v_z','w_x','w_y','w_z']
        expected += ['q_' + name for name in names] + ['dq_' + name for name in names]
        if header != expected:
            raise ValueError('Expected named Q1 57-column CSV, not G1 poses: ' + str(path))
        self.reference = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
        if len(self.reference) < 2 or not np.isfinite(self.reference).all():
            raise ValueError('Invalid reference')
        if np.max(np.abs(np.linalg.norm(self.reference[:,3:7], axis=1)-1)) > 1e-3:
            raise ValueError('Nonunit reference quaternions')
        if not np.isclose(sim.model.opt.timestep*sim.decimation, .02):
            raise ValueError('Archived references require 50 Hz control')
        self.limits = sim.model.jnt_range[sim.model.actuator_trnid[:,0]]
        self.rng = np.random.default_rng(seed)
        self.random_start, self.jitter, self.residual_scale = random_start, jitter, residual_scale
        self.root_vel = int(sim.model.jnt_dofadr[sim.root_joint])
        self.reset()

    def reset(self):
        sim, ref = self.sim, self.reference
        data = sim.data
        mujoco.mj_resetData(sim.model, data)
        self.frame = int(self.rng.integers(len(ref)-1)) if self.random_start and self.rng.random() < .5 else 0
        self.start_frame = self.frame
        self.ended = False
        row = ref[self.frame]
        self.origin = row[:2].copy()
        a, v = sim.root_addr, self.root_vel
        data.qpos[a:a+7] = [0,0,row[2]+.01,*row[[6,3,4,5]]]
        data.qpos[sim.pos_addrs] = np.clip(row[13:35]+self.rng.normal(0,self.jitter,22), self.limits[:,0],self.limits[:,1])
        data.qvel[v:v+3] = quat_rotate(row[3:7], row[7:10])
        data.qvel[v+3:v+6] = row[10:13]
        data.qvel[sim.vel_addrs] = row[35:57]
        data.qpos[sim.ball_addr:sim.ball_addr+7] = [30,30,.11,1,0,0,0]
        mujoco.mj_forward(sim.model,data)
        self.last_action = np.zeros(22)
        self.stats = dict(reward=0., steps=0, joint_squared=0., xy_squared=0., orientation_squared=0., clipped=0., min_height=float(data.qpos[a+2]))
        return self.observe()

    def observe(self):
        row = self.reference[self.frame]
        return tracking_observation(self.sim,row,self.frame,len(self.reference),row[:2]-self.origin,
                                    self.last_action,self.position_feedback)

    def step(self, latent):
        sim, ref = self.sim, self.reference
        data, model, a, v = sim.data, sim.model, sim.root_addr, self.root_vel
        if self.ended or self.frame >= len(ref)-1:
            raise RuntimeError('Call reset after terminal transition')
        latent = np.asarray(latent)
        if latent.shape != (22,) or not np.isfinite(latent).all():
            raise FloatingPointError('Invalid residual action')
        nominal = (ref[self.frame,13:35]-sim.default_pos)/sim.action_scale
        raw = nominal + self.residual_scale*latent
        clip = sim.cfg['normalization']['clip_actions']
        action = np.clip(raw,-clip,clip)
        target = np.clip(sim.default_pos+sim.action_scale*action, self.limits[:,0],self.limits[:,1])
        rate = float(np.square(action-self.last_action).mean())
        self.last_action = action.copy()
        cause = None
        for _ in range(sim.decimation):
            torque = sim.kp*(target-data.qpos[sim.pos_addrs])-sim.kd*data.qvel[sim.vel_addrs]
            data.ctrl[:] = np.clip(torque,-sim.effort_limits,sim.effort_limits)
            mujoco.mj_step(model,data)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise FloatingPointError('Nonfinite native physics')
            self.stats['min_height'] = min(self.stats['min_height'],float(data.qpos[a+2]))
            if data.qpos[a+2] < sim.cfg['rewards']['terminate_height']:
                cause = 'fall_height'; break
            if np.square(data.qvel[v:v+6]).sum() > sim.cfg['rewards']['terminate_vel']:
                cause = 'fall_velocity'; break
        self.frame += 1
        row = ref[self.frame]
        joint = float(np.square(data.qpos[sim.pos_addrs]-row[13:35]).mean())
        velocity = float(np.square(data.qvel[sim.vel_addrs]-row[35:57]).mean())
        xy = float(np.square(data.qpos[a:a+2]-(row[:2]-self.origin)).sum())
        height = float((data.qpos[a+2]-row[2])**2)
        actual, expected = data.qpos[a+3:a+7], row[[6,3,4,5]]
        angle = float(2*np.arccos(np.clip(abs(np.dot(actual,expected)/(np.linalg.norm(actual)*np.linalg.norm(expected))),0,1)))
        reward = (.4*np.exp(-joint/.0225)+.2*np.exp(-angle**2/.16)
                  +.15*np.exp(-height/.0025)+.15*np.exp(-xy/.09)
                  +.1*np.exp(-velocity/25)-.01*rate)
        if cause:
            reward -= 2.
        elif self.frame == len(ref)-1:
            cause = 'clip_complete'
        stats = self.stats
        stats['reward'] += float(reward); stats['steps'] += 1
        stats['joint_squared'] += joint; stats['xy_squared'] += xy; stats['orientation_squared'] += angle**2
        stats['clipped'] += float((np.abs(raw)>clip).mean())
        info = None
        if cause:
            n = stats['steps']
            info = dict(result=cause,start_frame=self.start_frame,control_steps=n,duration_s=float(data.time),
                        episode_return=stats['reward'],joint_rmse_rad=float(np.sqrt(stats['joint_squared']/n)),
                        root_xy_rmse_m=float(np.sqrt(stats['xy_squared']/n)),orientation_rmse_rad=float(np.sqrt(stats['orientation_squared']/n)),
                        action_clipped_fraction=stats['clipped']/n,minimum_height_m=stats['min_height'])
            info.update(final_root_xy_m=data.qpos[a:a+2].tolist(),reference_final_xy_m=(row[:2]-self.origin).tolist(),final_xy_error_m=float(np.sqrt(xy)))
            info['tracking_success_proxy'] = bool(cause == 'clip_complete' and info['joint_rmse_rad']<.15 and info['root_xy_rmse_m']<.30 and info['orientation_rmse_rad']<.35)
        self.ended = bool(cause)
        return self.observe(),float(reward),self.ended,info


class TrackingPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(OBS_DIM,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,22))
        self.critic = nn.Sequential(nn.Linear(OBS_DIM,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,1))
        nn.init.zeros_(self.actor[-1].weight); nn.init.zeros_(self.actor[-1].bias)
        self.logstd = nn.Parameter(torch.full((22,),-1.5))

    def forward(self, obs):
        mean = self.actor(obs)
        dist = torch.distributions.Normal(mean,self.logstd.exp().expand_as(mean))
        return dist,self.critic(obs).squeeze(-1)


def gae(rewards,values,dones,last_value,gamma=.99,lam=.95):
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        next_value = last_value if t == len(rewards)-1 else values[t+1]
        mask = (~dones[t]).to(rewards.dtype)
        delta = rewards[t]+gamma*mask*next_value-values[t]
        carry = delta+gamma*lam*mask*carry
        advantages[t] = carry
    return advantages,advantages+values


def evaluate(policy,path,seeds,device,residual_scale,jitter,position_feedback=True,
             *,choose_action=None,decision_latency=False):
    episodes=[]
    was_training=policy.training
    policy.eval()
    cuda_devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    # Constructing native runtime models consumes Torch RNG. Evaluation must not change the training RNG stream.
    with torch.random.fork_rng(devices=cuda_devices):
        for seed in seeds:
            env=MotionEnv(path,seed,residual_scale,random_start=False,jitter=jitter,position_feedback=position_feedback)
            obs=env.observe()
            timings=[]
            while True:
                if decision_latency:
                    started=time.perf_counter_ns()
                with torch.no_grad():
                    inputs=torch.as_tensor(obs,device=device).unsqueeze(0)
                    action=policy.actor(inputs) if choose_action is None else choose_action(inputs)
                    action=action[0].cpu().numpy()
                if decision_latency:
                    timings.append((time.perf_counter_ns()-started)/1e6)
                obs,_,done,info=env.step(action)
                if done:
                    if decision_latency:
                        info['mean_decision_ms']=float(np.mean(timings))
                        info['p95_decision_ms']=float(np.percentile(timings,95))
                    episodes.append(dict(seed=seed,**info));break
    policy.train(was_training)
    return dict(episodes=episodes,episode_count=len(episodes),
                completed=sum(x['result']=='clip_complete' for x in episodes),
                tracking_successes=sum(x['tracking_success_proxy'] for x in episodes),
                mean_duration_s=float(np.mean([x['duration_s'] for x in episodes])),
                mean_return=float(np.mean([x['episode_return'] for x in episodes])),
                mean_joint_rmse_rad=float(np.mean([x['joint_rmse_rad'] for x in episodes])),
                mean_root_xy_rmse_m=float(np.mean([x['root_xy_rmse_m'] for x in episodes])),
                mean_orientation_rmse_rad=float(np.mean([x['orientation_rmse_rad'] for x in episodes])),
                mean_final_xy_error_m=float(np.mean([x['final_xy_error_m'] for x in episodes])),
                scope='Same training clip, unseen initial joint perturbation seeds; not unseen-motion or soccer generalization')


def selection_score(report):
    return report['tracking_successes'],report['completed'],report['mean_return']


def load_warm_start(policy,checkpoint,motion,residual_scale):
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if saved.get('format')!='q1_reference_feedback_pilot_v1':
        raise ValueError('--init must be a v1 motion skill, not a soccer model or v2 checkpoint')
    old_cfg=saved['config']
    if old_cfg['motion_sha256']!=digest(motion) or old_cfg['residual_scale']!=residual_scale:
        raise ValueError('Motion or action scale differs from warm-start checkpoint')
    for key,relative in [('runtime_sha256','shared/supermimic/expert/runtime.py'),('config_sha256','shared/supermimic/expert/configs/Q1.yaml'),('scene_sha256','shared/supermimic/expert/resources/q1_description/q1_soccer.xml')]:
        if old_cfg[key]!=digest(ROOT/relative):raise ValueError('Warm-start runtime differs: '+key)
    state=policy.state_dict()
    for key,target in state.items():
        source=saved['policy'][key]
        if key in ('actor.0.weight','critic.0.weight'):
            if source.shape!=(128,100):raise ValueError('Invalid v1 first layer')
            expanded=torch.zeros_like(target);expanded[:,:100]=source.to(target.device)
            state[key]=expanded
        else:
            if source.shape!=target.shape:raise ValueError('Warm-start shape mismatch: '+key)
            state[key]=source.to(target.device)
    policy.load_state_dict(state,strict=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motion',type=Path,default=ROOT/'shared/supermimic/expert/resources/motions/q1/male1_side_step_left.csv')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--init',type=Path,required=True,help='Warm-start a v1 skill policy; optimizer is reset')
    parser.add_argument('--disable-position-feedback',action='store_true',help='Matched control: zero the added XY inputs')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--iterations',type=int,default=100)
    parser.add_argument('--envs',type=int,default=8)
    parser.add_argument('--steps',type=int,default=64)
    parser.add_argument('--epochs',type=int,default=4)
    parser.add_argument('--minibatch',type=int,default=256)
    parser.add_argument('--lr',type=float,default=3e-4)
    parser.add_argument('--residual-scale',type=float,default=.25)
    parser.add_argument('--jitter',type=float,default=.005)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--eval-every',type=int,default=10)
    parser.add_argument('--eval-episodes',type=int,default=4)
    parser.add_argument('--test-episodes',type=int,default=8)
    parser.add_argument('--validation-seed',type=int,default=510000)
    parser.add_argument('--test-seed',type=int,default=610000)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    if min(args.iterations,args.envs,args.steps,args.epochs,args.minibatch,args.eval_every,args.eval_episodes,args.test_episodes,args.threads)<1 or args.envs*args.steps<2:
        parser.error('Counts must be positive; rollout batch must contain at least two transitions')
    if not (np.isfinite(args.lr) and args.lr>0 and np.isfinite(args.residual_scale) and 0<args.residual_scale<=1 and np.isfinite(args.jitter) and 0<=args.jitter<=.05) or args.seed<0:
        parser.error('Invalid optimizer/action/perturbation scale or seed')
    validation_seeds=list(range(args.validation_seed,args.validation_seed+args.eval_episodes))
    test_seeds=list(range(args.test_seed,args.test_seed+args.test_episodes))
    training_seeds=list(range(args.seed+1000,args.seed+1000+args.envs))
    if min(args.validation_seed,args.test_seed)<0 or set(validation_seeds)&set(test_seeds) or (set(validation_seeds)|set(test_seeds))&set(training_seeds):
        parser.error('Training, validation and test reset seed sets must be nonnegative and disjoint')
    args.motion=args.motion.expanduser().resolve()
    device=torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if device.type=='cuda':
        probe=torch.randn(32,32,device=device,requires_grad=True)
        (probe@probe).square().mean().backward();torch.cuda.synchronize()
    output=args.output or ROOT/'logs'/('motion-il-xy-'+('off-' if args.disable_position_feedback else 'on-')+datetime.now(ZoneInfo('Asia/Macau')).strftime('%Y%m%d-%H%M%S'))
    if output.exists():raise FileExistsError(output)
    envs=[MotionEnv(args.motion,args.seed+1000+i,args.residual_scale,True,args.jitter,position_feedback=not args.disable_position_feedback) for i in range(args.envs)]
    torch.manual_seed(args.seed)
    policy=TrackingPolicy().to(device)
    load_warm_start(policy,args.init,args.motion,args.residual_scale)
    optimizer=torch.optim.Adam(policy.parameters(),lr=args.lr)
    output.mkdir(parents=True)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    settings.update(source_root=str(ROOT),run_directory=str(output.resolve()),method='reference-tracking imitation via PPO',checkpoint_format=FORMAT,observation_contract=OBS_CONTRACT,
                    observation_dim=OBS_DIM,physics='native MuJoCo CPU, sequential environments',device=str(device),
                    motion_sha256=digest(args.motion),runtime_sha256=digest(ROOT/'shared/supermimic/expert/runtime.py'),
                    scene_sha256=digest(ROOT/'shared/supermimic/expert/resources/q1_description/q1_soccer.xml'),
                    config_sha256=digest(ROOT/'shared/supermimic/expert/configs/Q1.yaml'),script_sha256=digest(Path(__file__)),
                    torch=str(torch.__version__),mujoco=mujoco.__version__,initialization='v1 skill warm-start; added XY first-layer weights zero; fresh optimizer',init_sha256=digest(args.init),position_feedback=not args.disable_position_feedback,position_feedback_source='Privileged simulator root XY relative to reference; estimator or distillation needed before soccer deployment',
                    task='Reference joint/orientation/height/XY/velocity tracking; no ball task',
                    reset='50% frame0, 50% random reference frame during training; frame0 evaluation',
                    action_contract='reference normalized action + residual_scale * Gaussian latent; action clamp, joint target clamp, effort clamp',
                    tracking_success_proxy='full clip complete AND joint RMSE<0.15rad AND root XY RMSE<0.30m AND orientation RMSE<0.35rad; uncalibrated diagnostic',
                    limits='Standalone skill pilot, not interchangeable with VisionPolicy. No soccer improvement claim. Motion reference dynamic feasibility not established.',
                    reward=dict(pose_weight=.4,pose_mse_scale=.0225,orientation_weight=.2,orientation_squared_scale=.16,
                                height_weight=.15,height_squared_scale=.0025,xy_weight=.15,xy_squared_scale=.09,
                                velocity_weight=.1,velocity_mse_scale=25,action_rate_penalty=.01,fall_penalty=2),
                    ppo=dict(gamma=.99,gae_lambda=.95,clip=.2,entropy_coefficient=.001,value_coefficient=.5,target_kl=.03,grad_clip=.5),
                    validation_seeds=validation_seeds,test_seeds=test_seeds,training_seeds=training_seeds)
    write_json(output/'config.json',settings)
    (output/'train_motion_il_v2.py').write_bytes(Path(__file__).read_bytes())
    def save(name,iteration,validation):
        torch.save(dict(format=FORMAT,policy={k:v.detach().cpu().clone() for k,v in policy.state_dict().items()},
                        iteration=iteration,validation=validation,config=settings),output/name)
    baseline=evaluate(policy,args.motion,settings['validation_seeds'],device,args.residual_scale,args.jitter,position_feedback=not args.disable_position_feedback)
    write_json(output/'validation_initial.json',baseline)
    save('initial.pt',0,baseline);save('best.pt',0,baseline)
    best=selection_score(baseline);best_iteration=0
    print('Initial validation:',json.dumps({k:v for k,v in baseline.items() if k!='episodes'}),flush=True)
    obs=np.stack([env.observe() for env in envs])
    started=time.monotonic()
    total=0
    metrics_path=output/'metrics.jsonl'
    for iteration in range(1,args.iterations+1):
        policy.eval()
        buffer={k:[] for k in ['obs','action','logp','value','reward','done']}
        completed=[]
        for _ in range(args.steps):
            tensor=torch.as_tensor(obs,device=device)
            with torch.no_grad():
                dist,value=policy(tensor);action=dist.sample();logp=dist.log_prob(action).sum(-1)
            rows=[env.step(a) for env,a in zip(envs,action.cpu().numpy())]
            for key,item in [('obs',tensor),('action',action),('logp',logp),('value',value),
                             ('reward',torch.tensor([r[1] for r in rows],device=device,dtype=torch.float32)),
                             ('done',torch.tensor([r[2] for r in rows],device=device,dtype=torch.bool))]:
                buffer[key].append(item)
            obs=np.stack([env.reset() if row[2] else row[0] for env,row in zip(envs,rows)])
            completed.extend(row[3] for row in rows if row[3] is not None)
            total+=args.envs
        batch={k:torch.stack(v) for k,v in buffer.items()}
        with torch.no_grad():
            _,last_value=policy(torch.as_tensor(obs,device=device))
        advantage,returns=gae(batch['reward'],batch['value'],batch['done'],last_value)
        advantage=(advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
        flat={k:v.flatten(0,1) for k,v in batch.items()}
        advantage,returns=advantage.flatten(),returns.flatten()
        policy.train();kls=[];losses=[];stop=False
        for _ in range(args.epochs):
            for indices in torch.randperm(len(returns),device=device).split(args.minibatch):
                dist,value=policy(flat['obs'][indices])
                logratio=dist.log_prob(flat['action'][indices]).sum(-1)-flat['logp'][indices]
                ratio=logratio.exp()
                kl=((ratio-1)-logratio).mean()
                if not torch.isfinite(kl):
                    raise FloatingPointError('Nonfinite policy KL')
                kls.append(float(kl.detach()))
                if kl.detach()>.03:
                    stop=True;break
                actor=-torch.minimum(ratio*advantage[indices],ratio.clamp(.8,1.2)*advantage[indices]).mean()
                value_loss=(value-returns[indices]).square().mean()
                loss=actor+.5*value_loss-.001*dist.entropy().sum(-1).mean()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite PPO loss')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(),.5,error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():policy.logstd.clamp_(-3,0)
                losses.append(float(loss.detach()))
            if stop:break
        record=dict(iteration=iteration,total_steps=total,elapsed_s=time.monotonic()-started,
                    samples_per_second=total/max(1e-6,time.monotonic()-started),mean_reward=float(batch['reward'].mean()),
                    loss=float(np.mean(losses)) if losses else 0.,approx_kl=float(np.mean(kls)),
                    kl_stopped=stop,completed_training_segments=len(completed),
                    training_segment_completions=sum(x['result']=='clip_complete' for x in completed))
        if iteration%args.eval_every==0 or iteration==args.iterations:
            validation=evaluate(policy,args.motion,settings['validation_seeds'],device,args.residual_scale,args.jitter,position_feedback=not args.disable_position_feedback)
            write_json(output/f'validation_{iteration:04d}.json',validation)
            record['validation']={k:v for k,v in validation.items() if k!='episodes'}
            save('last.pt',iteration,validation)
            if selection_score(validation)>best:
                best=selection_score(validation);best_iteration=iteration;save('best.pt',iteration,validation)
        with metrics_path.open('a') as stream:stream.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
    # Freeze selection before first use of the held-out perturbation seeds.
    write_json(output/'selection.json',dict(selected_iteration=best_iteration,selection_source='validation only',score=list(best),checkpoint_sha256=digest(output/'best.pt')))
    for checkpoint,name in [('initial.pt','test_initial.json'),('best.pt','test_best.json')]:
        saved=torch.load(output/checkpoint,map_location=device,weights_only=True)
        if saved['format']!=FORMAT:raise ValueError('Unexpected checkpoint format')
        policy.load_state_dict(saved['policy'],strict=True)
        test=evaluate(policy,args.motion,settings['test_seeds'],device,args.residual_scale,args.jitter,position_feedback=not args.disable_position_feedback)
        test['checkpoint_sha256']=digest(output/checkpoint)
        write_json(output/name,test)
        print(name,json.dumps({k:v for k,v in test.items() if k!='episodes'}),flush=True)
    write_json(output/'status.json',dict(training_complete=True,iterations=args.iterations,total_steps=total,
                                       selected_iteration=best_iteration,soccer_evaluated=False,original_soccer_model_modified=False))
    print('Finished:',output,flush=True)


if __name__=='__main__':main()
