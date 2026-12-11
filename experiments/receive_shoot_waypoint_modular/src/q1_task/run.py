"""Run and audit rule-constrained Q1 search/dribble/shoot experiments."""
import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime
import hashlib,json,math,signal,time,uuid
import csv
from pathlib import Path
import numpy as np
import torch
import mujoco
from q1_demo.config import ROOT,CHECKPOINT
from q1_demo.session import write_json
from q1_demo.startup import StartupBlend
from .environment import MatchEnv
from .rules import profile_document
from .tactics import TacticalPolicy,HybridPolicy
from .shot_audit import confirmed_kick,qualifying_final_shot
from .viewer import ViewerStateGuard
from .visual_search import camera_sees_ball
from .navigation import MotionFootballPolicy
from .locomotion import GroundAudit
from .dribble import CarryPolicy,DribbleAudit
from expert.runtime import draw_camera_frustum
from expert.policy import ActorCritic


def summarize(rows,planned):
    n=len(rows)
    failures=Counter()
    for r in rows:
        if r.get('stage','full')=='dribble':
            if r.get('dribble_stage_success',False):continue
            if not r['detected_ball']:reason='ball_not_detected'
            elif 'carry_new_touches' not in r:reason='no_dribble_handoff'
            elif r.get('carry_max_tilt_deg',0.)>=30. or r.get('carry_nonfoot_ground_seconds',0.)>=.02:reason='carry_motion_quality_failed'
            elif r['carry_new_touches']<2:reason='insufficient_new_carry_touches'
            else:reason='insufficient_sustained_carry'
            failures[reason]+=1;continue
        if r.get('stage','full')=='navigate':
            if r.get('navigation_success',False):continue
            if r.get('first_camera_detection_s') is None:reason='ball_not_seen_in_camera'
            elif r.get('max_body_tilt_after_1s_deg',0.)>=30. or r.get('nonfoot_ground_seconds',0.)>=.02:reason='motion_quality_failed'
            else:reason='not_close_and_settled'
            failures[reason]+=1;continue
        if r['sequence_success']:continue
        if not r['detected_ball']:reason='ball_not_detected'
        elif not r.get('real_foot_contact',False):reason='no_foot_contact'
        elif r.get('dribble_required',True) and not r['controlled_dribble']:reason='insufficient_controlled_dribble'
        elif r.get('dribble_required',True) and r.get('best_geometric_quality',0.)<r.get('initial_geometric_quality',0.)+.1:
            reason='better_position_not_reached'
        elif not r.get('final_shot_executed',False):reason='no_qualifying_final_kick'
        else:reason='final_kick_without_goal'
        failures[reason]+=1
    return dict(episodes=n,planned_episodes=planned,completed_all=n==planned,
        legal_goals=sum(r['legal_goal'] for r in rows),
        sequence_successes=sum(r['sequence_success'] for r in rows),
        navigation_successes=sum(r.get('navigation_success',False) for r in rows),
        dribble_stage_successes=sum(r.get('dribble_stage_success',False) for r in rows),
        approached_from_distance_successes=sum(r.get('navigation_success',False) and r.get('navigation_requires_approach',False) for r in rows),
        dribble_then_goal_successes=sum(r['sequence_success'] and r.get('dribble_required',True) for r in rows),
        controlled_dribbles=sum(r['controlled_dribble'] for r in rows),
        final_shot_episodes=sum(r.get('final_shot_executed',False) for r in rows),
        real_foot_contact_episodes=sum(r.get('real_foot_contact',False) for r in rows),
        confirmed_kick_episodes=sum(r.get('confirmed_kicks',0)>0 for r in rows),
        goals_without_final_shot=sum(r.get('goal_without_qualifying_final_shot',False) for r in rows),
        detected_ball=sum(r['detected_ball'] for r in rows),
        camera_confirmed_detections=(sum(r.get('first_camera_detection_s') is not None for r in rows)
            if all('first_camera_detection_s' in r for r in rows) else None),
        rule_events=dict(Counter(r['termination'] for r in rows)),
        failure_diagnosis=dict(failures),
        legal_goal_rate=sum(r['legal_goal'] for r in rows)/n if n else 0.,
        sequence_success_rate=sum(r['sequence_success'] for r in rows)/n if n else 0.)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--controller',choices=['expert','tactical','hybrid','motion','carry'],default='hybrid')
    cli.add_argument('--stage',choices=['full','navigate','dribble'],default='full',help='Separate full football, stable approach and sustained dribble audits')
    cli.add_argument('--checkpoint',type=Path,default=CHECKPOINT)
    cli.add_argument('--shooting-checkpoint',type=Path,help='Optional separately trained rolling-ball shooting skill; hybrid or motion controller')
    cli.add_argument('--searching-checkpoint',type=Path,help='Optional learned search skill, used only for stalled SEARCH with --navigation-mode recover')
    cli.add_argument('--shot-atlas',type=Path,help='Optional measured shooting-position table, conditional on its documented initialization')
    cli.add_argument('--handoff-seconds',type=float,default=0.,help='Optional action blend between expert and dribbler; experimental')
    cli.add_argument('--shot-gate',choices=['reachable','legacy'],default='reachable',help='Require a recent, reachable ball and aligned body before requesting a shot')
    cli.add_argument('--near-ball-memory-seconds',type=float,default=1.,help='Experimental memory extension only while dribbling a recently nearby ball')
    cli.add_argument('--navigation-mode',choices=['expert','recover','active'],default='expert',help='Recover: redirect only after sensed position/heading stall; active is an experimental full waypoint controller')
    cli.add_argument('--cohorts',nargs='+',choices=['uniform','behind','sideline','corner','dribble'],default=['uniform','behind','sideline','corner','dribble'])
    cli.add_argument('--trials',type=int,default=5);cli.add_argument('--seed',type=int,default=910021)
    cli.add_argument('--seconds',type=float,default=60.);cli.add_argument('--gui',action='store_true')
    cli.add_argument('--camera',choices=['field','follow'],default='field',help='Viewer camera only')
    cli.add_argument('--playback-speed',type=float,default=1.,help='Viewer wall-clock pacing only; does not change physics')
    cli.add_argument('--no-frustum',action='store_true',help='Hide the visual camera frustum (F toggles it in the viewer)')
    cli.add_argument('--frustum-range',type=float,default=2.5,help='Display length only; does not change perception range')
    cli.add_argument('--require-success',action='store_true',help='Exit 2 unless every planned episode passes the selected stage audit')
    cli.add_argument('--output',type=Path);args=cli.parse_args()
    if not math.isfinite(args.playback_speed) or args.playback_speed<=0:cli.error('--playback-speed must be finite and positive')
    if args.trials<1 or not math.isfinite(args.seconds) or args.seconds<=0:raise ValueError('Positive trials/time required')
    if not math.isfinite(args.handoff_seconds) or args.handoff_seconds<0:raise ValueError('Nonnegative handoff time required')
    if not math.isfinite(args.near_ball_memory_seconds) or args.near_ball_memory_seconds<1.:
        raise ValueError('Near-ball memory must be finite and >=1 second')
    if not math.isfinite(args.frustum_range) or args.frustum_range<=0:raise ValueError('Positive frustum display length required')
    if args.shooting_checkpoint and args.controller not in ('hybrid','motion'):raise ValueError('Shooting skill requires a skill controller')
    if args.searching_checkpoint and (args.controller!='hybrid' or args.navigation_mode!='recover'):
        raise ValueError('Learned search requires --controller hybrid --navigation-mode recover')
    if args.controller=='carry' and args.stage!='dribble':raise ValueError('Carry controller currently requires --stage dribble')
    torch.set_num_threads(2)
    folder=args.output or ROOT/'task_runs'/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
    folder.mkdir(parents=True,exist_ok=False)
    planned=args.trials*len(args.cohorts);rows=[];stopped=[False]
    previous=signal.signal(signal.SIGINT,lambda *_:stopped.__setitem__(0,True))
    frustum_visible=[not args.no_frustum]
    atlas=json.loads(args.shot_atlas.read_text(encoding='utf-8')) if args.shot_atlas else None
    if atlas and atlas['checkpoint_sha256']!=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest():
        raise ValueError('Shot atlas must match the original expert used for shooting')
    manifest=dict(status='running',controller=args.controller,config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        task_audit_version='physical-contact-v2',
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        checkpoint_training=torch.load(args.checkpoint,map_location='cpu',weights_only=True).get('training'),
        shooting_checkpoint_sha256=hashlib.sha256(args.shooting_checkpoint.read_bytes()).hexdigest() if args.shooting_checkpoint else None,
        shooting_checkpoint_training=torch.load(args.shooting_checkpoint,map_location='cpu',weights_only=True).get('training') if args.shooting_checkpoint else None,
        searching_checkpoint_sha256=hashlib.sha256(args.searching_checkpoint.read_bytes()).hexdigest() if args.searching_checkpoint else None,
        searching_checkpoint_training=torch.load(args.searching_checkpoint,map_location='cpu',weights_only=True).get('training') if args.searching_checkpoint else None,
        expert_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        rule_profile=profile_document(),physics='MuJoCo actual PD/torque actions; collision crossbars added in memory',
        planner_inputs='79-D sensed observation only; true ball state used only by referee and task auditor',
        policy_conditioning='goal-vector features replaced by local waypoint for tactical controller',
        navigation_control='active mode: sensed search direction with virtual goal length2.5m, ramp to6m during search seconds2..5; approach length2.5..8m according to body alignment; dribble entry0.65m/exit0.95m; expert mode preserves prior controller',
        navigation_recovery='recover mode preserves original dribble thresholds; after >=3s with <0.12m displacement and <0.3rad accumulated turning, redirects gentle search until ball observation returns, or approach2s; cooldown2s; sensed localization only',
        goal_area_navigation='in recover mode, own sensed position x>5.5 and abs(y)<1.8 with distant/unseen ball uses gentle local search and approach before reaching the frame; learned search used elsewhere after stall',
        shooting_quality='geometric surrogate, not measured scoring probability',
        shooting_dispatch='optional specialist: sensed shooting position ready, fresh ball within 0.25..1.5m, heading error <1rad; uses original sensors and causal history',
        shooting_atlas_sha256=hashlib.sha256(args.shot_atlas.read_bytes()).hexdigest() if args.shot_atlas else None,
        startup_control=dict(hold=.5,ramp=.4),
        task_success='legal goal + physical goalward foot release; if initial geometry poor: >=1m continuous controlled displacement + >=2 touches + >=0.5s control + better geometry BEFORE final physical release; planner phase labels are not success criteria',
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')})
    manifest['navigation_success_criteria']='Actual camera detection; actual ball distance <=0.8m, root speed <0.18m/s for >=0.4s, >=1s elapsed; if initially >0.8m, root displacement >=0.2m; tilt after1s <30deg, height >=0.28m, nonfoot ground support <0.02s. Navigation is not a football-task success.'
    if args.stage=='dribble':manifest['dribble_success_criteria']='After sensed handoff: >=1m continuous controlled displacement, >=2s control, >=2 new separated foot contacts, >=0.8m toward fixed sensed destination; current distance<=0.8m and ball speed<=0.8m/s, tilt<30deg, height>=0.28m, nonfoot support<0.02s, no referee event. A stage success is not a football goal.'
    if args.controller=='carry':
        manifest['policy_conditioning']='Frozen verified navigator; sensor-only handoff before ball occlusion, then learned dribbler with raw ball channels, fixed sensed destination, causal local-waypoint history and 0.3s action handoff. No hidden ball state enters policy.'
        manifest['active_navigation_checkpoint_sha256']=manifest['expert_sha256']
        manifest['navigation_control']='Verified MotionFootballPolicy navigation_only until three-frame sensed ball <=1.25m, age<=0.3s, sensed root speed<1.1m/s, upright>0.85 and >=1s elapsed; then fixed learned carry actor. Existing navigate-stage controller remains unchanged.'
    if args.controller=='motion':
        manifest['active_navigation_checkpoint_sha256']=manifest['expert_sha256']
        manifest['policy_conditioning']='Raw vision only enters the planner. The frozen official walking actor receives explicit virtual command features in channels6:13 and causal command history, with original proprioception and executed-action feedback. Virtual target visibility is not counted as ball detection.'
        manifest['navigation_control']='Continuous walking scan or field waypoints; three consecutive visible sensor frames confirm the ball; direct approach and braking precede goal-side positioning. Steering/braking slew limits; no body or ball state writes after reset.'
    write_json(folder/'run.json',manifest)
    for p in Path(__file__).parent.glob('*.py'):
        (folder/'source').mkdir(exist_ok=True);(folder/'source'/p.name).write_bytes(p.read_bytes())
    try:
        expert=None
        dribbler=None
        shooter=None
        searcher=None
        for group,cohort in enumerate(args.cohorts):
            for trial in range(args.trials):
                if stopped[0]:break
                seed=args.seed+group*10000+trial;torch.manual_seed(seed)
                env=MatchEnv(seed,cohort,args.seconds);p=env.player
                motion_audit=GroundAudit(env);max_tilt=0.;min_height=float('inf');navigation_hold=0.;navigation_success=False
                carry_audit=DribbleAudit(env,motion_audit) if args.stage=='dribble' else None
                initial_ball_distance=env.base.ball_distance();navigation_requires_approach=initial_ball_distance>.8
                initial_robot=p.data.qpos[p.root_addr:p.root_addr+2].copy();nav_trace=[]
                if expert is None:
                    expert=ActorCritic(p.cfg);expert.load_state_dict(torch.load(CHECKPOINT if args.controller in ('hybrid','motion','carry') else args.checkpoint,map_location='cpu',weights_only=True)['model']);expert.eval()
                    if args.controller in ('hybrid','motion','carry'):
                        dribbler=ActorCritic(p.cfg);dribbler.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True)['model']);dribbler.eval()
                        if args.shooting_checkpoint:
                            shooter=ActorCritic(p.cfg);shooter.load_state_dict(torch.load(args.shooting_checkpoint,map_location='cpu',weights_only=True)['model']);shooter.eval()
                        if args.searching_checkpoint:
                            searcher=ActorCritic(p.cfg);searcher.load_state_dict(torch.load(args.searching_checkpoint,map_location='cpu',weights_only=True)['model']);searcher.eval()
                policy=HybridPolicy(dribbler,expert,atlas,args.handoff_seconds,args.shot_gate,shooter,args.near_ball_memory_seconds,args.navigation_mode,searcher) if args.controller=='hybrid' else (TacticalPolicy(expert,atlas,args.shot_gate,args.near_ball_memory_seconds) if args.controller=='tactical' else expert)
                if args.controller=='motion':policy=MotionFootballPolicy(dribbler,expert,atlas,shooter,args.stage=='navigate')
                if args.controller=='carry':policy=CarryPolicy(dribbler,expert)
                executed=StartupBlend(policy,.5,.4,.02)
                obs=p.prepared_observation.copy();hist=np.repeat(obs[None],50,0)
                trace=[];detected=False;first_seen=None;first_camera_seen=None;last_phase=None;last_status=None;cause=None
                displayed_contacts=0;displayed_releases=0;last_skill=None
                if args.gui:
                    from expert.play import managed_viewer
                    def key_callback(key):
                        if key in (ord('F'),ord('f')):frustum_visible[0]=not frustum_visible[0]
                    context=managed_viewer(p.model,p.data,key_callback=key_callback)
                else:context=nullcontext(None)
                wall_start=time.perf_counter();last_render=-1.
                print(cohort,seed,'start',env.layout,flush=True)
                with context as viewer:
                    if viewer is not None:
                        viewer.cam.lookat[:]=[0.,0.,.5];viewer.cam.distance=5.5 if args.camera=='follow' else 15.;viewer.cam.elevation=-25;viewer.cam.azimuth=90.
                        viewer_guard=ViewerStateGuard(p.model,p.data)
                    while not cause:
                        # This is the same frame that the controller receives.
                        if obs[8]>.5:
                            detected=True
                            if first_camera_seen is None and camera_sees_ball(p):first_camera_seen=float(p.data.time)
                            if first_seen is None:
                                first_seen=float(p.data.time)
                                print(f'  {first_seen:.3f}s SENSED BALL_DETECTED | observed range={np.linalg.norm(obs[6:8]):.2f}m',flush=True)
                        with torch.inference_mode():
                            action=executed(torch.from_numpy(obs[None]),torch.from_numpy(hist[None]))[0].numpy()
                        decision=getattr(policy,'last_decision',None)
                        if carry_audit is not None and not carry_audit.active and decision is not None and decision.phase=='DRIBBLE':
                            target=policy.commander.target if args.controller=='carry' else policy.tactics.target_for(decision.estimated_ball)
                            carry_audit.start(target)
                            print(f'  {p.data.time:.2f}s DRIBBLE_HANDOFF | new physical carry audit started',flush=True)
                        if decision is not None and decision.phase=='SHOOT' and last_phase!='SHOOT':env.audit_shot_request()
                        action_jump=float(np.linalg.norm(action-p.actions))
                        skill=getattr(policy,'active_skill',args.controller)
                        if skill!=last_skill:
                            print(f'  {p.data.time:.2f}s ACTIVE_SKILL {skill}',flush=True);last_skill=skill
                        obs,cause=env.step(action);hist=np.concatenate((obs[None],hist[:-1]),0)
                        root_v=p.model.jnt_dofadr[p.root_joint]
                        measured_speed=float(np.linalg.norm(p.data.qvel[root_v:root_v+2]))
                        tilt=math.degrees(math.acos(float(np.clip(-obs[2],-1.,1.))))
                        if p.data.time>=1.:
                            max_tilt=max(max_tilt,tilt);min_height=min(min_height,float(p.data.qpos[p.root_addr+2]))
                        close=(first_camera_seen is not None and env.base.ball_distance()<=.8 and measured_speed<.18 and -obs[2]>.8)
                        if navigation_requires_approach:close=close and np.linalg.norm(p.data.qpos[p.root_addr:p.root_addr+2]-initial_robot)>=.2
                        navigation_hold=navigation_hold+.02 if close and not cause else 0.
                        if navigation_hold>=.4 and p.data.time>=1. and max_tilt<30. and min_height>=.28 and motion_audit.bad_time<.02:navigation_success=True
                        if args.stage=='navigate' and navigation_success:cause=cause or 'navigation_stage_success'
                        carry_metrics=carry_audit.metrics() if carry_audit is not None else {}
                        if args.stage=='dribble' and carry_metrics.get('dribble_stage_success'):cause=cause or 'dribble_stage_success'
                        d=getattr(policy,'last_decision',None)
                        phase=d.phase if d else 'EXPERT'
                        if args.controller=='motion':
                            estimate=d.estimated_ball if d.estimated_ball is not None else [float('nan')]*2
                            nav_trace.append([float(p.data.time),phase,math.atan2(float(obs[12]),float(obs[11])),d.desired_heading,
                                policy.steering,policy.braking,measured_speed,float(p.data.qvel[root_v+5]),*estimate,
                                float(p.data.time-policy.tactics.last_seen),policy.tactics.speed])
                        intent='SHOOT_REQUEST' if phase=='SHOOT' else phase
                        reason=d.shot_block_reason if d else None
                        status=(intent,reason)
                        if status!=last_status:
                            print(f'  {p.data.time:.2f}s INTENT {intent}'+(f' | blocked: {reason}' if reason else ''),flush=True)
                            last_status=status
                        last_phase=phase
                        for event in env.foot_contact_events[displayed_contacts:]:
                            print(f"  {event['time_s']:.3f}s PHYSICS FOOT_CONTACT",flush=True)
                        displayed_contacts=len(env.foot_contact_events)
                        for event in env.physical_releases[displayed_releases:]:
                            if confirmed_kick(event):
                                final=qualifying_final_shot(event,env.initial_quality,env.initial_quality<.38)
                                print(f"  {event['time_s']:.3f}s PHYSICS "+('FINAL_SHOT_CONFIRMED' if final else 'KICK_CONFIRMED')+
                                    f" | foot impulse={event['foot_impulse_ns']:.3f}Ns | goalward gain={event['goalward_speed_gain']:.3f}m/s",flush=True)
                        displayed_releases=len(env.physical_releases)
                        trace.append([p.data.time,*p.data.qpos[p.root_addr:p.root_addr+3],*p.data.qpos[p.ball_addr:p.ball_addr+3],
                            *p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+3],int(obs[8]>.5),env.dribble_m,
                            *(d.waypoint if d else [7.,0.]),d.quality if d else 0.,action_jump])
                        if stopped[0] or (viewer is not None and not viewer.is_running()):
                            cause=cause or 'interrupted';stopped[0]=True
                        if viewer is not None and viewer.is_running() and p.data.time-last_render>=1/60:
                            if args.camera=='follow':viewer.cam.lookat[:]=[*p.data.qpos[p.root_addr:p.root_addr+2],.4]
                            release=env.physical_releases[-1] if env.physical_releases else None
                            final=qualifying_final_shot(release,env.initial_quality,env.initial_quality<.38)
                            touch=f'{env.last_contact_time:.2f}s' if env.first_touch is not None else 'NONE'
                            root_v=p.model.jnt_dofadr[p.root_joint]
                            speed=float(np.linalg.norm(p.data.qvel[root_v:root_v+2]))
                            if args.stage=='dribble':
                                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                    'Stage\nSim time / root speed\nIntent / skill\nNew foot touches\nContinuous carry / control time\nCarry target progress\nDribble stage\nFull football',
                                    'LEARN DRIBBLING\n'+f'{p.data.time:.2f}s / {speed:.2f}m/s\n'+intent+' / '+skill+'\n'+
                                    str(carry_metrics.get('carry_new_touches',0))+'\n'+f"{carry_metrics.get('carry_continuous_m',0.):.2f}m / {carry_metrics.get('carry_control_seconds',0.):.2f}s\n"+
                                    f"{carry_metrics.get('carry_target_progress_m',0.):.2f}m\n"+('PASSED' if carry_metrics.get('dribble_stage_success') else 'IN PROGRESS')+'\nNOT EVALUATED'))
                            elif args.stage=='navigate':
                                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                    'Stage\nSim time / root speed\nBody tilt / foot steps\nIntent\nFirst actual camera detection\nActive skill\nNavigation\nFootball task',
                                    'FIND BALL + STABLE APPROACH\n'+f'{p.data.time:.2f}s / {speed:.2f}m/s\n{tilt:.1f}deg / {motion_audit.steps.tolist()}\n'+intent+'\n'+
                                    (f'{first_camera_seen:.2f}s' if first_camera_seen is not None else 'SEARCHING')+'\n'+skill+'\n'+
                                    ('PASSED' if navigation_success else 'IN PROGRESS')+'\nNOT EVALUATED'))
                            else:viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                'Sim time / root speed\nIntent\nFirst ball detection\nActive skill\nLast real foot contact\nFinal shot at better position\nTask',
                                f'{p.data.time:.2f}s / {speed:.2f}m/s\n'+intent+(f' ({reason})' if reason else '')+'\n'+(f'{first_seen:.2f}s' if first_seen is not None else 'SEARCHING')+'\n'+skill+'\n'+touch+'\n'+('CONFIRMED' if final else 'NOT CONFIRMED')+'\n'+
                                ('GOAL WITHOUT FINAL SHOT' if cause=='goal' and not final else 'IN PROGRESS')))
                            with viewer.lock():
                                viewer.user_scn.ngeom=0
                                if frustum_visible[0]:draw_camera_frustum(viewer.user_scn,p.model,p.data,p.cfg,args.frustum_range)
                            if viewer_guard.sync(viewer):
                                print('VIEWER_RESET: attack ended; relaunch the demo for a fresh state and sensor history.',flush=True)
                                cause=cause or 'viewer_reset';stopped[0]=True
                            last_render=float(p.data.time)
                            delay=float(p.data.time)/args.playback_speed-(time.perf_counter()-wall_start)
                            if delay>0:time.sleep(min(delay,.25))
                meta=env.outcome(policy)
                if carry_audit is not None:meta.update(carry_audit.metrics())
                meta.update(seed=seed,cohort=cohort,layout=env.layout,termination=cause,detected_ball=detected,first_detection_s=first_seen)
                meta['first_camera_detection_s']=first_camera_seen
                meta['navigation_recoveries']=getattr(policy,'recovery_count',0)
                meta.update(stage=args.stage,navigation_success=navigation_success,max_body_tilt_after_1s_deg=max_tilt,
                    min_body_height_after_1s_m=min_height if math.isfinite(min_height) else None,
                    navigation_requires_approach=navigation_requires_approach,initial_ball_distance_m=initial_ball_distance,
                    nonfoot_ground_seconds=motion_audit.bad_time,foot_steps=motion_audit.steps.tolist())
                identifier=f'episode-{len(rows)+1:03d}-{cohort}-{seed}'
                write_json(folder/(identifier+'.json'),meta)
                if nav_trace:
                    with (folder/(identifier+'-navigation.csv')).open('w',newline='',encoding='utf-8') as stream:
                        writer=csv.writer(stream);writer.writerow(['time','phase','yaw','desired_heading','steering','braking','root_speed','root_wz',
                            'estimated_ball_x','estimated_ball_y','observation_age','estimated_root_speed']);writer.writerows(nav_trace)
                np.savetxt(folder/(identifier+'.csv'),np.asarray(trace),delimiter=',',comments='',
                    header='time,robot_x,robot_y,robot_z,ball_x,ball_y,ball_z,ball_vx,ball_vy,ball_vz,visible,controlled_displacement_m,waypoint_x,waypoint_y,geometric_quality,action_jump_norm')
                rows.append(meta);write_json(folder/'summary.json',summarize(rows,planned))
                print('RESULT',cause,'controlled_dribble',meta['controlled_dribble'],'sequence',meta['sequence_success'],flush=True)
                if meta['goal_without_qualifying_final_shot']:
                    print('TASK FAILED: goal from earlier contact; no qualifying final shot at improved position.',flush=True)
                print('LAST REAL FOOT CONTACT:',meta['last_foot_contact_s'],'| FINAL SHOT EXECUTED:',meta['final_shot_executed'],flush=True)
        manifest['status']='interrupted' if stopped[0] else 'completed'
    except BaseException as exc:
        manifest.update(status='error',error=str(exc));raise
    finally:
        write_json(folder/'summary.json',summarize(rows,planned));write_json(folder/'run.json',manifest)
        signal.signal(signal.SIGINT,previous)
    print(json.dumps(summarize(rows,planned),indent=2));print('Saved:',folder)
    if stopped[0]:return 130
    success_key={'navigate':'navigation_success','dribble':'dribble_stage_success','full':'sequence_success'}[args.stage]
    if args.require_success and (len(rows)!=planned or not all(r[success_key] for r in rows)):return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
