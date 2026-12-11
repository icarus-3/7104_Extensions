"""Movement-only checks: commanded standing, walking and turning under real PD physics."""
import argparse,hashlib,json,math,time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import uuid
import mujoco
import numpy as np
import torch
from q1_demo.config import CHECKPOINT,ROOT
from q1_demo.session import write_json
from q1_demo.startup import StartupBlend
from expert.policy import ActorCritic
from expert.runtime import draw_camera_frustum
from .environment import MatchEnv
from .viewer import ViewerStateGuard


class MovementPolicy(torch.nn.Module):
    """Explicit command adapter; commanded features are not ball detections.

    Real joint, gravity, gyro and executed-action feedback stay intact. This
    isolated movement drill does not claim visual search or a football success.
    """
    def __init__(self,actor,mode='forward',angle=.25,target_distance=1.5,frame='body',yaw_rate=.15):
        super().__init__();self.actor=actor;self.mode=mode;self.angle=angle
        self.target_distance=target_distance;self.frame=frame;self.steps=0
        self.command_history=None;self.current_angle=0.
        self.initial_yaw=None;self.yaw_rate=yaw_rate
        self.movement_gain=0.;self.current_command='stand'

    def forward(self,obs,history):
        elapsed=self.steps*.02;self.steps+=1
        if self.mode=='stand':return torch.zeros((len(obs),22),device=obs.device,dtype=obs.dtype)
        direction=1. if self.mode=='left' else (-1. if self.mode=='right' else 0.)
        self.movement_gain=1.;yaw_increment=direction*self.yaw_rate*max(0.,elapsed-3.)
        braking=0.
        self.current_command=self.mode if elapsed>=3. else 'forward'
        if self.mode=='stop':
            braking=float(np.clip((elapsed-5.)/2.,0.,1.))
            self.current_command='forward' if elapsed<5. else ('brake' if elapsed<7. else 'stand')
        elif self.mode=='sequence':
            self.movement_gain=float(np.clip((elapsed-2.),0.,1.))
            braking=float(np.clip((elapsed-8.)/2.,0.,1.))
            yaw_increment=self.yaw_rate*float(np.clip(elapsed-4.,0.,4.))
            self.current_command='stand' if elapsed<2. or elapsed>=10. else ('forward' if elapsed<4. else ('left' if elapsed<8. else 'brake'))
        measured_yaw=math.atan2(float(obs[0,12]),float(obs[0,11]))
        if self.initial_yaw is None:self.initial_yaw=measured_yaw
        desired_yaw=self.initial_yaw+yaw_increment
        error=math.atan2(math.sin(desired_yaw-measured_yaw),math.cos(desired_yaw-measured_yaw))
        self.current_angle=float(np.clip(1.2*error-.12*float(obs[0,5]),-self.angle,self.angle))
        return self.command_action(obs,self.current_angle,braking,self.movement_gain)

    def drive(self,obs,desired_heading,braking=0.,label='navigate'):
        """Use the verified motor command encoding for a sensed-world heading."""
        self.steps+=1
        measured=math.atan2(float(obs[0,12]),float(obs[0,11]))
        error=math.atan2(math.sin(desired_heading-measured),math.cos(desired_heading-measured))
        self.current_angle=float(np.clip(1.2*error-.12*float(obs[0,5]),-self.angle,self.angle))
        self.movement_gain=1.;self.current_command=label
        return self.command_action(obs,self.current_angle,float(np.clip(braking,0.,1.)),1.)

    def command_action(self,obs,steering,braking=0.,gain=1.):
        """Command channels plus unmodified measured proprioception/history."""
        self.current_angle=float(steering)
        c,s=math.cos(self.current_angle),math.sin(self.current_angle)
        command=obs.clone()
        command[:,6:9]=torch.tensor([self.target_distance*c,self.target_distance*s,1.],dtype=obs.dtype,device=obs.device)
        if braking>0.:
            near_distance=self.target_distance*(1.-braking)+.9*braking
            command[:,6:9]=torch.tensor([near_distance*c,near_distance*s,1.],dtype=obs.dtype,device=obs.device)
        goal_distance=8.-7.*braking
        command[:,9:11]=torch.tensor([goal_distance*c,goal_distance*s],dtype=obs.dtype,device=obs.device)
        if self.frame=='body':command[:,11:13]=torch.tensor([1.,0.],dtype=obs.dtype,device=obs.device)
        current=command[0].clone()
        if self.command_history is None:self.command_history=current[None].repeat(50,1)
        else:self.command_history=torch.cat((current[None],self.command_history[:-1]),0)
        return self.actor(command,self.command_history[None])*gain


class GroundAudit:
    def __init__(self,env):
        self.env=env;p=env.player
        self.feet=[p.model.body(n).id for n in p.cfg['asset']['foot_names']]
        self.root_body=p.model.jnt_bodyid[p.root_joint]
        self.robot_bodies=set()
        for body in range(p.model.nbody):
            ancestor=body
            while ancestor and ancestor!=self.root_body:ancestor=p.model.body_parentid[ancestor]
            if ancestor==self.root_body:self.robot_bodies.add(body)
        self.off=np.zeros(2);self.steps=np.zeros(2,dtype=int);self.bad_bodies=set();self.bad_time=0.
        original=env.on_physics
        def observe():original();self.observe()
        env.on_physics=observe

    def observe(self):
        p=self.env.player;dt=float(p.model.opt.timestep);contact=set();bad=set()
        for c in p.data.contact:
            if c.dist>0 or c.efc_address<0:continue
            a,b=map(int,p.model.geom_bodyid[np.asarray(c.geom)])
            partner=b if a==0 else (a if b==0 else None)
            if partner is None:continue
            if partner in self.feet:contact.add(partner)
            elif partner in self.robot_bodies:bad.add(partner)
        self.bad_bodies.update(bad)
        if bad:self.bad_time+=dt
        for i,body in enumerate(self.feet):
            if body in contact:
                if self.off[i]>=.04:self.steps[i]+=1
                self.off[i]=0.
            else:self.off[i]+=dt


def yaw_of(q):return math.atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]*q[2]+q[3]*q[3]))


def motion_result(trace,mode,cause,seconds,audit):
    a=np.asarray(trace);xy=a[:,1:3];yaw=np.unwrap(a[:,4])
    initial_yaw=yaw[0];delta=xy[-1]-xy[0]
    forward=float(delta@np.array([math.cos(initial_yaw),math.sin(initial_yaw)]))
    lateral=float(delta@np.array([-math.sin(initial_yaw),math.cos(initial_yaw)]))
    complete=cause=='collector_limit' and a[-1,0]>=seconds-1e-6
    settled=a[a[:,0]>=1.]
    tilt_max=float(settled[:,8].max()) if len(settled) else float(a[:,8].max())
    settled_height=float(settled[:,3].min()) if len(settled) else float(a[:,3].min())
    stable=complete and tilt_max<30. and settled_height>=.28 and audit.bad_time<.02
    turned=float(yaw[-1]-yaw[0])
    tail=a[a[:,0]>=a[-1,0]-1.]
    stop_speed=float(np.linalg.norm(tail[:,5:7],axis=1).mean())
    stop_drift=float(np.linalg.norm(tail[-1,1:3]-tail[0,1:3]))
    if mode=='stand':met=stable and np.linalg.norm(delta)<.12
    elif mode=='forward':met=stable and forward>=1. and abs(lateral)<.4 and abs(turned)<.35 and min(audit.steps)>=2
    elif mode in ('stop','sequence'):
        met=stable and forward>=1. and stop_speed<.05 and stop_drift<.08 and min(audit.steps)>=2
        if mode=='sequence':met=met and turned>=.35
    else:met=stable and turned*(1 if mode=='left' else -1)>=.4 and min(audit.steps)>=2
    return dict(mode=mode,termination=cause,duration_s=float(a[-1,0]),movement_passed=bool(met),
        completed_duration=bool(complete),max_tilt_after_1s_deg=tilt_max,min_height_m=float(a[:,3].min()),
        forward_m=forward,lateral_m=lateral,net_yaw_rad=turned,
        path_length_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),
        final_1s_mean_speed_m_s=stop_speed,final_1s_drift_m=stop_drift,
        foot_steps=audit.steps.tolist(),nonfoot_ground_seconds=audit.bad_time,
        nonfoot_ground_bodies=[audit.env.player.model.body(i).name for i in sorted(audit.bad_bodies)],
        football_task_evaluated=False)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--modes',nargs='+',choices=['stand','forward','left','right','stop','sequence'],default=['stand','forward','left','right'])
    cli.add_argument('--trials',type=int,default=3);cli.add_argument('--seconds',type=float,default=10.)
    cli.add_argument('--seed',type=int,default=2000021);cli.add_argument('--angle',type=float,default=.25)
    cli.add_argument('--yaw-rate',type=float,default=.15)
    cli.add_argument('--target-distance',type=float,default=1.5);cli.add_argument('--frame',choices=['body','world'],default='body')
    cli.add_argument('--checkpoint',type=Path,default=CHECKPOINT);cli.add_argument('--gui',action='store_true')
    cli.add_argument('--camera',choices=['follow','field'],default='follow')
    cli.add_argument('--playback-speed',type=float,default=1.,help='Viewer pacing only, 0.25 gives slow-motion gait inspection')
    cli.add_argument('--output',type=Path);cli.add_argument('--require-success',action='store_true')
    args=cli.parse_args()
    if args.trials<1 or not np.isfinite(args.seconds) or args.seconds<2:raise ValueError('Positive trials and >=2 seconds required')
    if 'sequence' in args.modes and args.seconds<12:raise ValueError('Sequence needs >=12 seconds to include its final stop')
    if 'stop' in args.modes and args.seconds<9:raise ValueError('Stop drill needs >=9 seconds')
    if not all(np.isfinite(x) and x>0 for x in [args.angle,args.yaw_rate,args.target_distance]):raise ValueError('Positive finite command scales required')
    if not np.isfinite(args.playback_speed) or not .1<=args.playback_speed<=4.:raise ValueError('Playback speed must be in [0.1,4]')
    args.output=args.output or ROOT/'task_runs'/('movement-'+datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    manifest=dict(status='running',config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        scope='movement-only drill; ball/goal input features carry explicit locomotion commands, not detected ball positions',
        physics='same native MuJoCo, joint target bounds and effort limits; root pose set only at reset',
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(args.output/'run.json',manifest);rows=[];actor=None;interrupted=False
    try:
        for group,mode in enumerate(args.modes):
            for trial in range(args.trials):
                seed=args.seed+group*10000+trial;torch.manual_seed(seed);rng=np.random.default_rng(seed)
                initial_yaw=0. if trial==0 else float(rng.uniform(-math.pi,math.pi))
                env=MatchEnv(seed,'dribble',args.seconds)
                env.reset(seed,dict(robot_xy=[0.,0.],ball_xy=[6.3,4.1],yaw=initial_yaw,cohort='movement'))
                p=env.player;p.data.qpos[p.pos_addrs]+=rng.uniform(-.005,.005,22)
                mujoco.mj_forward(p.model,p.data);obs=p.prepare_observation();history=np.repeat(obs[None],50,0)
                audit=GroundAudit(env)
                if actor is None:
                    actor=ActorCritic(p.cfg);actor.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True)['model']);actor.eval()
                policy=MovementPolicy(actor,mode,args.angle,args.target_distance,args.frame,args.yaw_rate)
                executed=StartupBlend(policy,.5,.4);trace=[];cause=None
                if args.gui:
                    from expert.play import managed_viewer
                    context=managed_viewer(p.model,p.data)
                else:context=nullcontext(None)
                with context as viewer:
                    if viewer is not None:
                        viewer.cam.lookat[:]=[0.,0.,.5];viewer.cam.distance=6. if args.camera=='follow' else 15.;viewer.cam.azimuth=90.;viewer.cam.elevation=-25
                        guard=ViewerStateGuard(p.model,p.data)
                    started=time.perf_counter();last_render=-1.
                    while not cause:
                        with torch.inference_mode():action=executed(torch.from_numpy(obs[None]),torch.from_numpy(history[None]))[0].numpy()
                        obs,cause=env.step(action);history=np.concatenate((obs[None],history[:-1]),0)
                        q=p.data.qpos[p.root_addr+3:p.root_addr+7];v=p.model.jnt_dofadr[p.root_joint]
                        tilt=math.degrees(math.acos(float(np.clip(1-2*(q[1]**2+q[2]**2),-1,1))))
                        speed=float(np.linalg.norm(p.data.qvel[v:v+2]))
                        trace.append([float(p.data.time),*p.data.qpos[p.root_addr:p.root_addr+3],yaw_of(q),*p.data.qvel[v:v+2],p.data.qvel[v+5],tilt,policy.current_angle,policy.movement_gain])
                        if viewer is not None:
                            if not viewer.is_running():cause='interrupted';interrupted=True
                            elif p.data.time-last_render>=1/60:
                                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                    'MOVEMENT DRILL\nCommand\nSim time / playback\nRoot x/y\nRoot speed\nBody tilt\nReal foot steps\nBall task',
                                    'PD physics\n'+policy.current_command+f'\n{p.data.time:.2f}s / {args.playback_speed:.2f}x\n{p.data.qpos[p.root_addr]:.2f}, {p.data.qpos[p.root_addr+1]:.2f}m\n{speed:.2f}m/s\n{tilt:.1f}deg\n{audit.steps.tolist()}\nNOT EVALUATED'))
                                with viewer.lock():
                                    if args.camera=='follow':viewer.cam.lookat[:]=[*p.data.qpos[p.root_addr:p.root_addr+2],.5]
                                    viewer.user_scn.ngeom=0;draw_camera_frustum(viewer.user_scn,p.model,p.data,p.cfg,2.5)
                                if guard.sync(viewer):cause='viewer_reset';interrupted=True
                                last_render=float(p.data.time)
                                delay=p.data.time/args.playback_speed-(time.perf_counter()-started)
                                if delay>0:time.sleep(min(delay,.2))
                row=motion_result(trace,mode,cause,args.seconds,audit);row.update(seed=seed,initial_yaw=initial_yaw)
                name=f'episode-{len(rows)+1:03d}-{mode}-{seed}';rows.append(row)
                write_json(args.output/(name+'.json'),row)
                np.savetxt(args.output/(name+'.csv'),np.asarray(trace),delimiter=',',comments='',
                    header='time,root_x,root_y,root_z,yaw,root_vx,root_vy,root_wz,tilt_degrees,command_angle,movement_gain')
                print(mode,seed,cause,'passed',row['movement_passed'],'forward',round(row['forward_m'],2),
                    'yaw',round(row['net_yaw_rad'],2),'steps',row['foot_steps'],'tilt',round(row['max_tilt_after_1s_deg'],1),flush=True)
                if interrupted:break
            if interrupted:break
        manifest['status']='interrupted' if interrupted else 'completed'
    except BaseException as exc:manifest.update(status='error',error=str(exc));raise
    finally:
        summary=dict(episodes=len(rows),passed=sum(r['movement_passed'] for r in rows),
            falls=sum(r['termination']=='fall' for r in rows),per_mode={m:dict(episodes=sum(r['mode']==m for r in rows),
            passed=sum(r['movement_passed'] for r in rows if r['mode']==m)) for m in args.modes},football_task_evaluated=False)
        write_json(args.output/'summary.json',summary);write_json(args.output/'run.json',manifest)
    print(json.dumps(summary,indent=2))
    print('Saved:',args.output)
    if interrupted:return 130
    return 2 if args.require_success and not all(r['movement_passed'] for r in rows) else 0


if __name__=='__main__':raise SystemExit(main())
