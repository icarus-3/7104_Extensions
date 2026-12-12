"""Paired MuJoCo drill for receiving an incoming pass and scoring after control."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from q1_demo.config import CHECKPOINT, ROOT
from q1_demo.session import write_json
from q1_demo.startup import StartupBlend
from q1_task.environment import MatchEnv
from q1_task.locomotion import MovementPolicy
from q1_task.shot_audit import confirmed_kick
from expert.policy import ActorCritic
from expert.runtime import quat_mul, quat_rotate

SHOT = ROOT / 'training_runs/rolling-shot-v1/iteration-0200.pth'
CARRY = ROOT / 'training_runs/dribble-v1/iteration-0200.pth'
ARRIVAL_CARRY = ROOT / 'training_runs/arrival-dribble-v1/iteration-0300.pth'
MOTION = ROOT / 'shared/supermimic/expert/resources/motions/q1/male1_side_step_left.csv'
DT = .02
ALIGN_TIMEOUT = .80
ALIGN_HOLD_STEPS = 3
REPOSITION_LIMIT_S = .60


class ReceiveStatus:
    """Keep the same physical receive criterion in training and full evaluation."""

    def __init__(self):
        self.held = 0.
        self.time = None

    def update(self, env):
        p = env.player
        speed = np.linalg.norm(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2])
        if env.first_touch is not None and not env.touching and env.base.ball_distance() <= .8 and speed <= .8:
            self.held += DT
        else:
            self.held = 0.
        if self.time is None and self.held >= .12:
            self.time = float(p.data.time)
        return float(speed)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pass_layout(seed):
    rng = np.random.default_rng(seed)
    robot = np.array([3.3, rng.uniform(-.22, .22)])
    target = robot + np.array([.30, rng.uniform(.04, .42)])
    ball = target + np.array([rng.uniform(.75, 1.15), rng.uniform(-.13, .13)])
    toward = target - ball
    velocity = toward / np.linalg.norm(toward) * rng.uniform(.45, .85)
    return dict(cohort='incoming_pass', robot_xy=robot.tolist(), ball_xy=ball.tolist(),
                yaw=0., ball_velocity_xy=velocity.tolist())


def load_actor(checkpoint, cfg):
    actor = ActorCritic(cfg)
    actor.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'])
    return actor.eval()


class Sidestep:
    """Map the reference into the current world heading, preserving all physical state."""

    def __init__(self, checkpoint, motion):
        from .train_motion_il_v2 import FORMAT, TrackingPolicy, tracking_observation

        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        cfg = saved.get('config', {})
        if saved.get('format') != FORMAT or not cfg.get('position_feedback'):
            raise ValueError('Expected the v2 PPO checkpoint with XY feedback enabled')
        if sha256(motion) != cfg['motion_sha256']:
            raise ValueError('Reference motion differs from the PPO checkpoint')
        self.reference = np.loadtxt(motion, skiprows=1, delimiter=',')
        self.residual_scale = cfg['residual_scale']
        self.policy = TrackingPolicy().eval()
        self.policy.load_state_dict(saved['policy'])
        self.tracking_observation = tracking_observation
        self.clip = None
        self.frame = 0

    def start(self, player):
        data = player.data
        current = data.qpos[player.root_addr:player.root_addr+7]
        w, x, y, z = current[3:]
        qx, qy, qz, qw = self.reference[0, 3:7]
        yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        reference_yaw = math.atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
        half = (yaw-reference_yaw)/2
        rotation = np.array([0., 0., math.sin(half), math.cos(half)])
        self.clip = self.reference.copy()
        for row in self.clip:
            delta = np.r_[row[:2]-self.reference[0,:2],0.]
            row[:2] = current[:2] + quat_rotate(rotation, delta)[:2]
            row[3:7] = quat_mul(rotation, row[3:7])
        self.frame = 0

    def action(self, player):
        frame = self.frame
        row = self.clip[frame]
        obs = self.tracking_observation(player, row, frame, len(self.clip), row[:2], player.actions, True)
        residual = self.policy.actor(torch.from_numpy(obs[None]))[0].numpy()
        nominal = (row[13:35]-player.default_pos)/player.action_scale
        self.frame += 1
        return nominal + self.residual_scale * residual


def ready_to_shoot(env):
    p = env.player
    ball = p.data.qpos[p.ball_addr:p.ball_addr+2]
    root = p.data.qpos[p.root_addr:p.root_addr+7]
    w, x, y, z = root[3:]
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    desired = math.atan2(-ball[1], 7.-ball[0])
    heading_error = math.atan2(math.sin(desired-yaw), math.cos(desired-yaw))
    return (env.base.ball_distance() <= .90 and abs(heading_error) < .65
            and root[2] > .30 and 1-2*(x*x+y*y) > .86)


def alignment_blockers(env):
    p = env.player
    ball = p.data.qpos[p.ball_addr:p.ball_addr+2]
    root = p.data.qpos[p.root_addr:p.root_addr+7]
    w, x, y, z = root[3:]
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    lateral = np.array([-forward[1], forward[0]])
    relative = ball-root[:2]
    heading = math.atan2(-ball[1], 7.-ball[0])-yaw
    floor = p.model.geom('floor').id
    supporting = any(c.dist <= 0. and c.efc_address >= 0
                     and floor in c.geom and any(int(g) in env.base.foot_geoms for g in c.geom)
                     for c in p.data.contact)
    blockers = []
    if not .12 <= forward@relative <= .75 or abs(lateral@relative) > .32:
        blockers.append('ball_outside_front_window')
    if abs(math.atan2(math.sin(heading), math.cos(heading))) >= .45:
        blockers.append('facing_away')
    if np.linalg.norm(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]) > .60:
        blockers.append('ball_too_fast')
    if not supporting or env.touching:
        blockers.append('unstable_support_or_ball_contact')
    return blockers


class ShotReposition:
    """Use short forward arcs toward the goal side of a slow ball."""

    def __init__(self, actor):
        self.motor = MovementPolicy(actor, angle=.35)
        self.started = None
        self.initial_error = None
        self.last_error = None
        self.reason = None
        self.steps = 0

    @staticmethod
    def geometry(env):
        p = env.player
        ball = p.data.qpos[p.ball_addr:p.ball_addr+2]
        speed = p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]
        root = p.data.qpos[p.root_addr:p.root_addr+2]
        predicted_ball = ball + .15*speed
        goal_vector = np.array([7., 0.])-predicted_ball
        direction = goal_vector/max(1e-9, np.linalg.norm(goal_vector))
        side = np.array([-direction[1], direction[0]])
        delta = predicted_ball-.33*direction-root
        return float(delta@direction), float(delta@side), math.atan2(direction[1], direction[0]), float(np.linalg.norm(speed))

    def defer_shot(self, env, now, base_ready):
        if self.reason is not None:
            return False
        forward, lateral, _, speed = self.geometry(env)
        if self.started is None:
            if not base_ready or not .16 < abs(lateral) <= .48 or not -.14 <= forward <= .45 or speed > .65:
                return False
            self.started = now
            self.initial_error = abs(lateral)
        self.last_error = abs(lateral)
        if abs(lateral) <= .13 and -.18 <= forward <= .27 and base_ready:
            self.reason = 'aligned'
        elif speed > .85 or env.base.ball_distance() > 1.:
            self.reason = 'ball_moving_away'
        elif now-self.started >= REPOSITION_LIMIT_S:
            self.reason = 'released_at_timeout'
        return self.reason is None

    def action(self, env, obs, ordinary_action, now):
        forward, lateral, heading, _ = self.geometry(env)
        correction = float(np.clip(math.atan2(lateral, max(.25, forward+.18)), -.48, .48))
        braking = float(np.clip(1.-math.hypot(forward, lateral), .55, .90))
        proposed = self.motor.drive(torch.from_numpy(obs[None]), heading+correction, braking)[0].numpy()
        share = min(.65, (now-self.started)/.16)
        self.steps += 1
        return ordinary_action + share*(proposed-ordinary_action)

    def report(self):
        return dict(start_s=self.started, control_steps=self.steps, exit_reason=self.reason,
                    initial_lateral_error_m=self.initial_error, final_lateral_error_m=self.last_error)


def run_episode(env, seed, layout, receiver, shooter=None, sidestep=None, *,
                capture_handoff=False, shot_gate='baseline', reposition_actor=None, on_frame=None,
                receive_correction=None):
    torch.manual_seed(seed)
    env.player.rng = np.random.default_rng(seed)
    obs = env.reset(seed, layout)
    p = env.player
    history = np.repeat(obs[None], 50, axis=0)
    receiver = StartupBlend(receiver, .5, .4, DT)
    receive_time = None
    shoot_time = None
    reception = ReceiveStatus()
    if receive_correction is not None:
        receive_correction.reset()
    side_used = False
    dispatch_action = None
    phases = []
    aligned_steps = 0
    gate_timeout = False
    blocked = Counter()
    reposition = ShotReposition(reposition_actor) if reposition_actor is not None else None
    if sidestep is not None and layout['ball_xy'][1]-layout['robot_xy'][1] >= .20:
        sidestep.start(p)
        side_used = True
        phases.append(dict(phase='ALIGN', time_s=0.))
    if on_frame is not None:
        on_frame(env, receive_time, shoot_time, None)
    for _ in range(math.ceil(env.seconds/DT) + 1):
        now = float(p.data.time)
        active = side_used and sidestep.frame < len(sidestep.clip)-1
        if active and (env.first_touch is not None or env.base.ball_distance() < .48):
            sidestep.frame = len(sidestep.clip)-1
            active = False
        eligible = (not active and shoot_time is None and receive_time is not None
                    and (shooter is not None or (capture_handoff and not env.touching)))
        ready = eligible and ready_to_shoot(env)
        stepping = eligible and reposition is not None and reposition.defer_shot(env, now, ready)
        if stepping and reposition.steps == 0:
            phases.append(dict(phase='REPOSITION', time_s=now))
        if eligible and shot_gate == 'aligned' and not gate_timeout:
            reasons = alignment_blockers(env)
            blocked.update(reasons)
            aligned_steps = aligned_steps + 1 if ready and not reasons else 0
            ready = aligned_steps >= ALIGN_HOLD_STEPS
            if not ready and now-receive_time >= ALIGN_TIMEOUT:
                gate_timeout = True
                phases.append(dict(phase='ALIGN_TIMEOUT', time_s=now))
        if ready and not gate_timeout and not stepping:
            if capture_handoff:
                from q1_task.shot_states import capture
                return capture(env, obs, history, seed)
            shoot_time = now
            dispatch_action = p.actions.copy()
            phases.append(dict(phase='SHOOT', time_s=now))
            if hasattr(shooter, 'reset'):
                shooter.reset()
        with torch.inference_mode():
            if active:
                action = sidestep.action(p)
            else:
                policy = shooter if shoot_time is not None else receiver
                action = policy(torch.from_numpy(obs[None]), torch.from_numpy(history[None]))[0].numpy()
                if shoot_time is not None:
                    mix = min(1., (now-shoot_time)/.12)
                    action = (1.-mix)*dispatch_action + mix*action
                elif stepping:
                    action = reposition.action(env, obs, action, now)
                elif receive_time is None and receive_correction is not None:
                    action = receive_correction.apply(obs, history, now, action)
        obs, cause = env.step(action)
        history = np.concatenate((obs[None], history[:-1]), axis=0)
        reception.update(env)
        if receive_time is None and reception.time is not None:
            receive_time = reception.time
            phases.append(dict(phase='RECEIVED', time_s=receive_time))
        if on_frame is not None:
            on_frame(env, receive_time, shoot_time, cause)
        if cause:
            break
    if capture_handoff:
        return None
    kicks = [release for release in env.physical_releases if confirmed_kick(release)]
    post_receive = [release for release in kicks
                    if receive_time is not None and release['contact_start_s'] > receive_time]
    post_handoff = [release for release in post_receive
                    if shoot_time is not None and release['contact_start_s'] >= shoot_time]
    return dict(
        seed=seed, layout=layout, termination=cause, first_foot_contact_s=env.first_touch,
        receive_s=receive_time, shooting_handoff_s=shoot_time, sidestep_used=side_used,
        legal_goal=cause=='goal', confirmed_kicks=len(kicks), kicks_after_receiving=len(post_receive),
        receive_then_goal=bool(cause=='goal' and post_receive),
        shot_gate=shot_gate, gate_timeout=gate_timeout, alignment_blockers=dict(blocked),
        handoff_then_goal=bool(cause=='goal' and post_handoff),
        boundary_crossing_m=env.referee.crossing,
        reposition=reposition.report() if reposition is not None else None,
        physical_releases=env.physical_releases, phases=phases,
    )


def summarize(rows):
    return dict(episodes=len(rows), received=sum(row['receive_s'] is not None for row in rows),
                shooting_handoffs=sum(row['shooting_handoff_s'] is not None for row in rows),
                legal_goals=sum(row['legal_goal'] for row in rows),
                post_receive_kicks=sum(row['kicks_after_receiving'] > 0 for row in rows),
                receive_then_goal=sum(row['receive_then_goal'] for row in rows),
                handoff_then_goal=sum(row['handoff_then_goal'] for row in rows),
                gate_timeouts=sum(row['gate_timeout'] for row in rows),
                repositioned=sum(bool(row['reposition'] and row['reposition']['control_steps']) for row in rows),
                falls=sum(row['termination']=='fall' for row in rows),
                termination=dict(Counter(row['termination'] for row in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sidestep', type=Path, help='Frozen PPO v2 XY feedback checkpoint')
    parser.add_argument('--motion', type=Path, default=MOTION)
    parser.add_argument('--receiver', type=Path, default=CHECKPOINT)
    parser.add_argument('--shooter', type=Path, default=SHOT)
    parser.add_argument('--shot-ddpg', type=Path, help='Bounded DDPG correction for the same frozen shooter')
    parser.add_argument('--shooting-pair-only', action='store_true',
                        help='Compare only PPO and DDPG shooting with the same receiving controller')
    ablation = parser.add_mutually_exclusive_group()
    ablation.add_argument('--gate-ablation', action='store_true',
                        help='Keep the DDPG shooter fixed and compare the original and alignment gates')
    ablation.add_argument('--reposition-ablation', action='store_true',
                        help='Compare immediate shooting with goal-side movement before the same DDPG shot')
    ablation.add_argument('--receive-ppo', type=Path,
                        help='Compare this trained receive correction against the same frozen pipeline')
    parser.add_argument('--carry', type=Path)
    parser.add_argument('--carry-mode', choices=['raw', 'sensed'], default='raw',
                        help='Use raw observations or the trained navigation-to-carry wrapper')
    parser.add_argument('--seed', type=int, default=1830000)
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--seconds', type=float, default=12.)
    args = parser.parse_args()
    if args.trials < 1 or not math.isfinite(args.seconds) or args.seconds < 1:
        parser.error('Use a positive trial count and at least one second per trial')
    if args.shooting_pair_only and args.shot_ddpg is None:
        parser.error('--shooting-pair-only requires --shot-ddpg')
    if (args.gate_ablation or args.reposition_ablation or args.receive_ppo) and (args.shot_ddpg is None or args.shooting_pair_only):
        parser.error('A shot gate ablation requires --shot-ddpg and its own evaluation run')
    if args.receive_ppo and (args.carry_mode!='sensed' or args.sidestep):
        parser.error('--receive-ppo requires --carry-mode sensed without a sidestep override')
    args.carry = args.carry or (ARRIVAL_CARRY if args.carry_mode=='sensed' else CARRY)
    torch.set_num_threads(2)
    env = MatchEnv(args.seed, 'dribble', args.seconds)
    cfg = env.player.cfg
    receiver = load_actor(args.receiver, cfg)
    shooter = load_actor(args.shooter, cfg)
    carry = load_actor(args.carry, cfg)
    side = Sidestep(args.sidestep, args.motion) if args.sidestep else None
    arms = [('original_expert', receiver, None, None),
            ('expert_receive_then_ppo_shot', receiver, shooter, None),
            ('ppo_receive_then_ppo_shot', carry, shooter, None)]
    if side is not None:
        arms.append(('ppo_sidestep_then_ppo_shot', carry, shooter, side))
    shot_selection = None
    if args.shot_ddpg is not None:
        from .shot_ddpg import FORMAT as SHOT_FORMAT, ShotPolicy, actor_model
        saved = torch.load(args.shot_ddpg, map_location='cpu', weights_only=True)
        if saved.get('format') != SHOT_FORMAT or saved.get('shooter_sha256') != sha256(args.shooter):
            raise ValueError('Shot DDPG checkpoint does not match the selected base shooter')
        correction = actor_model()
        correction.load_state_dict(saved['actor'])
        ddpg = ShotPolicy(correction, shooter)
        shot_selection = saved['decision']
        arms.append(('ppo_receive_then_ddpg_shot', carry, ddpg, None))
        if side is not None:
            arms.append(('ppo_sidestep_then_ddpg_shot', carry, ddpg, side))
    if args.shooting_pair_only:
        prefix = 'ppo_sidestep_then_' if side is not None else 'ppo_receive_then_'
        arms = [arm for arm in arms if arm[0].startswith(prefix)]
    if args.gate_ablation:
        arms = [('baseline', carry, ddpg, side), ('aligned', carry, ddpg, side)]
    if args.reposition_ablation:
        arms = [('baseline', carry, ddpg, side), ('reposition', carry, ddpg, side)]
    receive_correction = None
    if args.receive_ppo:
        from .train_receive_ppo import FORMAT as RECEIVE_FORMAT, SCALE, ReceiveCorrection, ReceivePolicy
        state = torch.load(args.receive_ppo, map_location='cpu', weights_only=True)
        if (state.get('format')!=RECEIVE_FORMAT or state['carry_sha256']!=sha256(args.carry)
                or state['expert_sha256']!=sha256(args.receiver)):
            raise ValueError('Receive correction does not match the selected receiving models')
        receive_policy = ReceivePolicy().eval()
        receive_policy.load_state_dict(state['policy'])
        receive_correction = ReceiveCorrection(receive_policy, cfg['asset']['dof_names'],
                                               scale=state.get('scale', SCALE))
        arms = [('baseline', carry, ddpg, None), ('learned_receive', carry, ddpg, None)]

    args.output.mkdir(parents=True, exist_ok=False)
    rows = {name: [] for name, _, _, _ in arms}
    with (args.output/'episodes.jsonl').open('w') as stream:
        for seed in range(args.seed,args.seed+args.trials):
            layout = pass_layout(seed)
            for name, mover, shot, sidestep in arms:
                if mover is carry and args.carry_mode == 'sensed':
                    from q1_task.dribble import CarryPolicy
                    episode_mover = CarryPolicy(carry, receiver)
                else:
                    episode_mover = mover
                result = run_episode(env, seed, layout, episode_mover, shot, sidestep,
                                     shot_gate='aligned' if name=='aligned' else 'baseline',
                                     reposition_actor=receiver if name=='reposition' else None,
                                     receive_correction=receive_correction if name=='learned_receive' else None)
                rows[name].append(result)
                stream.write(json.dumps(dict(arm=name, **result))+'\n')
                stream.flush()
    summary = {name: summarize(episodes) for name, episodes in rows.items()}
    write_json(args.output/'comparison.json', dict(
        scope='Simulated incoming passes, matched layouts; true ball/root state used at handoff',
        receiver=str(args.receiver), carry=str(args.carry), carry_mode=args.carry_mode, shooter=str(args.shooter),
        sidestep=str(args.sidestep) if side else None,
        sidestep_sha256=sha256(args.sidestep) if side else None,
        shot_ddpg=str(args.shot_ddpg) if args.shot_ddpg else None, shot_ddpg_selected_decision=shot_selection,
        shot_ddpg_sha256=sha256(args.shot_ddpg) if args.shot_ddpg else None,
        gate_ablation=args.gate_ablation, alignment_timeout_s=ALIGN_TIMEOUT if args.gate_ablation else None,
        reposition_ablation=args.reposition_ablation,
        receive_ppo=str(args.receive_ppo) if args.receive_ppo else None,
        receive_ppo_sha256=sha256(args.receive_ppo) if args.receive_ppo else None,
        seed=args.seed, dt=DT, seconds=args.seconds, results=summary,
    ))
    print(summary, flush=True)


if __name__=='__main__':
    main()
