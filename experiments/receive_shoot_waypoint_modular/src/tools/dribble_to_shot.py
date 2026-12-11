"""Evaluate dribbling a stationary ball into a designated zone, then shooting."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import torch

from q1_task.dribble import CarryPolicy
from q1_task.shot_audit import confirmed_kick
from .receive_and_shoot import (
    ARRIVAL_CARRY, CHECKPOINT, ROOT, SHOT, MatchEnv, StartupBlend, load_actor, sha256, write_json,
)
from .shot_ddpg import FORMAT, ShotPolicy, actor_model

DEFAULT_DDPG = ROOT/'logs/shot-ddpg-receive-20261204-URCsBW/model/best.pt'
DT = .02
MIN_ZONE_PROGRESS_M = .60
MIN_CONTROL_SECONDS = .20


def layout(seed, start):
    rng = np.random.default_rng(seed)
    lateral = float(rng.uniform(-.24,.24))
    heading = float(rng.uniform(-.055,.055))
    offset = float(rng.uniform(-.10,.10))
    return dict(cohort='dribble_to_shot', robot_xy=[start-.70,lateral],
                ball_xy=[start,lateral+offset], yaw=heading, ball_velocity_xy=[0.,0.])


def in_zone(xy, center, half_size):
    return bool(np.all(np.abs(np.asarray(xy)-center) <= half_size))


class ZoneControl:
    def __init__(self, start, center, half_size, settle_speed, settle_seconds):
        self.start, self.center, self.half_size = start, center, half_size
        self.settle_speed, self.settle_seconds = settle_speed, settle_seconds
        self.first_entry = None
        self.entry_speed = None
        self.held = 0.
        self.peak_held = 0.

    def observe(self, env):
        p = env.player
        ball = p.data.qpos[p.ball_addr:p.ball_addr+2]
        speed = float(np.linalg.norm(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]))
        controlled = (env.first_touch is not None and env.controlled_seconds >= MIN_CONTROL_SECONDS
                      and ball[0]-self.start >= MIN_ZONE_PROGRESS_M and env.base.ball_distance() <= .85)
        inside = controlled and in_zone(ball,self.center,self.half_size)
        if inside and self.first_entry is None:
            self.first_entry = float(p.data.time)
            self.entry_speed = speed
        settled = inside and (self.settle_speed is None or (speed <= self.settle_speed and not env.touching))
        self.held = self.held+DT if settled else 0.
        self.peak_held = max(self.peak_held,self.held)
        return settled and self.held+1e-9 >= self.settle_seconds


def run(env, seed, start, center, half_size, carry, expert, shooter, *,
        settle_speed=None, settle_seconds=0., approach_scale=None, carry_gain=1., carry_correction=None,
        on_frame=None):
    env.player.rng = np.random.default_rng(seed)
    initial = layout(seed,start)
    obs = env.reset(seed,initial)
    history = np.repeat(obs[None],50,axis=0)
    p = env.player
    control = CarryPolicy(carry,expert,approach_scale=approach_scale)
    control.commander.target = center.copy()
    mover = StartupBlend(control,.5,.4,DT)
    zone = ZoneControl(start,center,half_size,settle_speed,settle_seconds)
    handoff_time = None
    if carry_correction is not None:
        carry_correction.reset()
    dispatch = None
    cause = None
    furthest_ball_x = start
    best_target_distance = float(np.linalg.norm(np.asarray(initial['ball_xy'])-center))
    if on_frame is not None:
        on_frame(env, zone, handoff_time, None)

    for _ in range(math.ceil(env.seconds/DT)+1):
        now = float(p.data.time)
        ball = p.data.qpos[p.ball_addr:p.ball_addr+2]
        furthest_ball_x=max(furthest_ball_x,float(ball[0]))
        best_target_distance=min(best_target_distance,float(np.linalg.norm(ball-center)))
        if zone.observe(env) and handoff_time is None:
            handoff_time = now
            dispatch = p.actions.copy()
            if hasattr(shooter,'reset'):
                shooter.reset()
        with torch.inference_mode():
            player = mover if handoff_time is None else shooter
            action = player(torch.from_numpy(obs[None]),torch.from_numpy(history[None]))[0].numpy()
            if handoff_time is None and control.handoff_time is not None:
                action = carry_gain*action
                if carry_correction is not None:
                    action = carry_correction.apply(obs,history,center,action)
            if dispatch is not None:
                mix = min(1.,(now-handoff_time)/.12)
                action = (1.-mix)*dispatch + mix*action
        obs,cause = env.step(action)
        history = np.concatenate((obs[None],history[:-1]))
        if on_frame is not None:
            on_frame(env, zone, handoff_time, cause)
        if cause:
            break

    new_kicks = [r for r in env.physical_releases
                 if handoff_time is not None and r['contact_start_s'] >= handoff_time and confirmed_kick(r)]
    # Credit the actual scoring kick, not an earlier touch inside the zone.
    last_kick_in_zone = bool(new_kicks and in_zone(new_kicks[-1]['contact_start_ball_xy_m'],center,half_size))
    return dict(
        seed=seed,layout=initial,termination=cause,zone_reached_s=zone.first_entry,shot_handoff_s=handoff_time,
        zone_ball_speed_m_s=zone.entry_speed,
        longest_zone_settle_s=zone.peak_held,
        distinct_foot_contacts=env.touch_events,controlled_seconds=env.controlled_seconds,
        furthest_ball_x_m=furthest_ball_x,best_ball_distance_to_zone_center_m=best_target_distance,
        confirmed_zone_kicks=sum(in_zone(r['contact_start_ball_xy_m'],center,half_size) for r in new_kicks),
        legal_goal=cause=='goal',dribble_then_zone_goal=bool(cause=='goal' and last_kick_in_zone),
        boundary_crossing_m=env.referee.crossing,physical_releases=env.physical_releases,
    )


def summarize(rows):
    return dict(episodes=len(rows),reached_zone=sum(r['zone_reached_s'] is not None for r in rows),
                handed_off=sum(r['shot_handoff_s'] is not None for r in rows),
                kicked_from_zone=sum(r['confirmed_zone_kicks']>0 for r in rows),
                legal_goals=sum(r['legal_goal'] for r in rows),
                dribble_then_zone_goals=sum(r['dribble_then_zone_goal'] for r in rows),
                termination=dict(Counter(r['termination'] for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--zone-center',type=float,nargs=2,default=(4.1,0.),metavar=('X','Y'))
    parser.add_argument('--zone-half-size',type=float,nargs=2,default=(.50,.65),metavar=('DX','DY'))
    parser.add_argument('--start-ball-x',type=float,default=2.4)
    parser.add_argument('--seed',type=int,default=1880000)
    parser.add_argument('--trials',type=int,default=24)
    parser.add_argument('--seconds',type=float,default=18.)
    parser.add_argument('--carry',type=Path,default=ARRIVAL_CARRY)
    parser.add_argument('--expert',type=Path,default=CHECKPOINT)
    parser.add_argument('--shooter',type=Path,default=SHOT)
    parser.add_argument('--shot-ddpg',type=Path,default=DEFAULT_DDPG)
    parser.add_argument('--settle-speed',type=float)
    parser.add_argument('--settle-seconds',type=float,default=0.)
    parser.add_argument('--approach-scale',type=float,help='Scale the dribble lookahead down near the zone')
    parser.add_argument('--carry-gain',type=float,default=1.,help='Scale actions only while the dribble skill is active')
    parser.add_argument('--penalty-test',action='store_true',
                        help='Compare original carry with slowing the carry command near the penalty spot')
    args = parser.parse_args()
    center = np.asarray(args.zone_center)
    side = np.asarray(args.zone_half_size)
    if (args.trials<1 or not math.isfinite(args.seconds) or args.seconds<=0. or
            not np.isfinite([*center,*side,args.start_ball_x]).all() or not (side>0.).all() or
            np.any(np.abs(center)+side > [6.9,4.4]) or
            not -6.2 < args.start_ball_x <= center[0]-side[0]-MIN_ZONE_PROGRESS_M):
        parser.error('Provide a positive trial budget and a playable zone at least 0.60 m ahead of the ball')
    if (not math.isfinite(args.settle_seconds) or args.settle_seconds < 0.
            or (args.settle_speed is not None and (not math.isfinite(args.settle_speed) or args.settle_speed <= 0.))
            or (args.approach_scale is not None and (not math.isfinite(args.approach_scale) or args.approach_scale <= 0.))
            or not 0. < args.carry_gain <= 1.):
        parser.error('Settle settings and approach scale must be finite and positive when set')
    if args.penalty_test and args.approach_scale is None:
        parser.error('--penalty-test requires --approach-scale')
    torch.set_num_threads(2)
    env = MatchEnv(args.seed,'dribble',args.seconds)
    cfg = env.player.cfg
    trained_carry, expert, shooter = (load_actor(path,cfg) for path in (args.carry,args.expert,args.shooter))
    saved = torch.load(args.shot_ddpg,map_location='cpu',weights_only=True)
    if saved.get('format')!=FORMAT or saved.get('shooter_sha256')!=sha256(args.shooter):
        raise ValueError('DDPG correction does not match the PPO shooter')
    correction = actor_model()
    correction.load_state_dict(saved['actor'])
    ddpg_shot=ShotPolicy(correction,shooter)
    methods={'ppo_shot':(shooter,args.approach_scale,args.carry_gain),
             'ddpg_shot':(ddpg_shot,args.approach_scale,args.carry_gain)}
    if args.penalty_test:
        methods={'original_carry':(ddpg_shot,None,1.),
                 'short_approach_carry':(ddpg_shot,args.approach_scale,args.carry_gain)}
    args.output.mkdir(parents=True)
    reports={name:[] for name in methods}
    with (args.output/'episodes.jsonl').open('w') as stream:
        for seed in range(args.seed,args.seed+args.trials):
            for name,(policy,approach_scale,carry_gain) in methods.items():
                row=run(env,seed,args.start_ball_x,center,side,trained_carry,expert,policy,
                        settle_speed=args.settle_speed,settle_seconds=args.settle_seconds,
                        approach_scale=approach_scale,carry_gain=carry_gain)
                reports[name].append(row)
                stream.write(json.dumps(dict(method=name,**row))+'\n')
                stream.flush()
            if (seed-args.seed+1)%6==0:
                print('Completed pairs:',seed-args.seed+1,flush=True)
    summary={name:summarize(rows) for name,rows in reports.items()}
    write_json(args.output/'comparison.json',dict(
        scenario='stationary ball followed by dribble and zone shot; no poles',
        provisional_layout=True, zone_center_xy_m=center.tolist(),zone_half_size_xy_m=side.tolist(),
        ball_start_x_m=args.start_ball_x,seconds=args.seconds,seed=args.seed,results=summary,
        minimum_control_seconds=MIN_CONTROL_SECONDS,minimum_forward_progress_m=MIN_ZONE_PROGRESS_M,
        settle_speed_m_s=args.settle_speed,settle_seconds=args.settle_seconds,
        approach_scale=args.approach_scale,penalty_test=args.penalty_test,carry_gain=args.carry_gain,
        carry_sha256=sha256(args.carry),shooter_sha256=sha256(args.shooter),ddpg_sha256=sha256(args.shot_ddpg),
    ))
    print(summary,flush=True)


if __name__=='__main__':
    main()
