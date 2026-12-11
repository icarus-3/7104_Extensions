"""Stage-wise drill: dribble to a zone, let the ball stop, then shoot.

Subcommands
  friction  Measure free-rolling ball deceleration in the same MuJoCo model and fit
            a stopping-distance model d(v) = c1*v + c2*v^2.
  evaluate  Paired comparison on identical seeds:
              baseline       original carry until the zone settle gate, then shot
              rest_release   stop pushing when predicted rest is in zone (needs friction)
              zone_instant   Route A: hand off to shooter as soon as controlled ball enters zone
              zone_envelope  Route A: after controlled zone entry, hand off as soon as the
                             robot enters the expert kick envelope (or on timeout inside zone)
            Every episode records per-stage metrics so a change can be attributed to
            carry, settle, kick posture or the shot itself.

Nothing here modifies existing weights or modules; it only reuses them.
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / 'vendor') not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / 'vendor'))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from q1_task.dribble import CarryPolicy  # noqa: E402
from q1_task.kick_envelope import KickEnvelope, kick_state  # noqa: E402
from q1_task.locomotion import MovementPolicy  # noqa: E402
from q1_task.shot_audit import confirmed_kick  # noqa: E402
from .dribble_to_shot import (  # noqa: E402
    ARRIVAL_CARRY, CHECKPOINT, DEFAULT_DDPG, DT, SHOT, MatchEnv, StartupBlend, ZoneControl,
    in_zone, layout, load_actor, sha256, write_json,
)
from .shot_ddpg import FORMAT, ShotPolicy, actor_model  # noqa: E402

GOAL = np.array([7., 0.])
REST_SPEED = .05
ENVELOPE_CANDIDATES = (
    ROOT_DIR / 'reports/expert-kick-envelope.json',
    ROOT_DIR.parent / 'q1_soccer_official_linux/reports/expert-kick-envelope.json',
)


def ball_xy(p):
    return p.data.qpos[p.ball_addr:p.ball_addr + 2].copy()


def ball_v(p):
    return p.data.qvel[p.ball_vel_addr:p.ball_vel_addr + 2].copy()


def root_xy(p):
    return p.data.qpos[p.root_addr:p.root_addr + 2].copy()


def med(values):
    values = [v for v in values if v is not None]
    return float(median(values)) if values else None


# --------------------------------------------------------------------------- friction


def friction(args):
    """Free roll with the robot far away; physics stepped directly so a robot fall
    cannot end the measurement. Ball contact parameters are those of MatchEnv."""
    env = MatchEnv(args.seed, 'dribble', 30.)
    p = env.player
    runs, samples = [], []
    sub = max(1, round(DT / p.model.opt.timestep))
    for i, v0 in enumerate(args.speeds):
        setup = dict(cohort='friction', robot_xy=[-5.5, -3.], ball_xy=[-3., 0.], yaw=0.,
                     ball_velocity_xy=[float(v0), 0.])
        env.reset(args.seed + i, setup)
        p.data.ctrl[:] = 0.
        start = ball_xy(p)
        trace = []
        step = 0
        while p.data.time < args.seconds:
            if step % sub == 0:
                trace.append((float(p.data.time), *ball_xy(p), float(np.linalg.norm(ball_v(p)))))
            mujoco.mj_step(p.model, p.data)
            step += 1
            if trace and trace[-1][3] < .005 and p.data.time > .2:
                break
        trace = np.asarray(trace)
        final = trace[-1, 1:3]
        # (speed now, distance still to roll) pairs from the whole trace.
        for t, x, y, s in trace:
            if s >= .03:
                samples.append((s, float(np.linalg.norm(final - [x, y]))))
        moving = trace[trace[:, 3] >= .03]
        decel = None
        if len(moving) >= 5:
            decel = float(-np.polyfit(moving[:, 0], moving[:, 3], 1)[0])
        runs.append(dict(initial_speed_m_s=float(v0), stopping_distance_m=float(np.linalg.norm(final - start)),
                         stopping_time_s=float(trace[-1, 0]), linear_fit_deceleration_m_s2=decel,
                         stopped=bool(trace[-1, 3] < .03)))
        print(json.dumps(runs[-1]), flush=True)
    s = np.asarray(samples)
    design = np.stack([s[:, 0], s[:, 0] ** 2], 1)
    (c1, c2), *_ = np.linalg.lstsq(design, s[:, 1], rcond=None)
    rmse = float(np.sqrt(np.mean((design @ [c1, c2] - s[:, 1]) ** 2)))
    args.output.mkdir(parents=True)
    report = dict(model='stopping_distance_m = c1*speed + c2*speed^2', c1=float(c1), c2=float(c2),
                  rmse_m=rmse, samples=len(s), runs=runs, timestep_s=float(p.model.opt.timestep),
                  note='Free roll on the MatchEnv field; robot kept >2.5 m away and not controlled.')
    write_json(args.output / 'friction.json', report)
    print(json.dumps(dict(c1=report['c1'], c2=report['c2'], rmse_m=rmse)), flush=True)


# --------------------------------------------------------------------------- controllers


class RestRelease:
    """Stop pushing once the free-roll rest point is inside the (shrunk) zone, then walk
    to a stand-off point behind the predicted rest point, facing the goal."""

    def __init__(self, actor, fit, center, half_size, *, margin, standoff, blend_s, min_brake):
        self.motor_actor = actor
        self.c1, self.c2 = fit['c1'], fit['c2']
        self.center, self.inner = center, half_size * margin
        self.standoff, self.blend_s, self.min_brake = standoff, blend_s, min_brake
        self.reset()

    def reset(self):
        self.motor = MovementPolicy(self.motor_actor, angle=.35)
        self.released_at = None
        self.dispatch = None
        self.info = None

    def predict(self, ball, velocity):
        speed = float(np.linalg.norm(velocity))
        if speed < 1e-3:
            return ball.copy()
        return ball + velocity / speed * (self.c1 * speed + self.c2 * speed * speed)

    def check(self, env, now, carry_action):
        p = env.player
        if self.released_at is not None or env.first_touch is None or env.touching:
            return self.released_at is not None
        ball, velocity = ball_xy(p), ball_v(p)
        rest = self.predict(ball, velocity)
        if not in_zone(rest, self.center, self.inner):
            return False
        self.released_at = now
        self.dispatch = carry_action.copy()
        self.info = dict(release_s=now, release_ball_xy=ball.tolist(),
                         release_ball_speed_m_s=float(np.linalg.norm(velocity)),
                         predicted_rest_xy=rest.tolist(),
                         release_robot_ball_distance_m=float(env.base.ball_distance()))
        return True

    def action(self, env, obs, now):
        p = env.player
        ball, velocity, root = ball_xy(p), ball_v(p), root_xy(p)
        rest = self.predict(ball, velocity)
        goal_dir = GOAL - rest
        goal_dir /= max(np.linalg.norm(goal_dir), 1e-9)
        target = rest - self.standoff * goal_dir
        delta = target - root
        distance = float(np.linalg.norm(delta))
        heading = math.atan2(delta[1], delta[0]) if distance > .12 else math.atan2(goal_dir[1], goal_dir[0])
        braking = float(np.clip(1. - distance, self.min_brake, .95))
        if float(np.linalg.norm(ball - root)) < .35:
            braking = .95
        proposed = self.motor.drive(torch.from_numpy(obs[None]), heading, braking, 'rest_wait')[0].numpy()
        share = min(1., (now - self.released_at) / self.blend_s) if self.blend_s > 0 else 1.
        return self.dispatch + share * (proposed - self.dispatch)


# --------------------------------------------------------------------------- episode


def run_episode(env, seed, args, center, half, carry, expert, shooter, envelope, mode, release, approach_scale):
    p = env.player
    torch.manual_seed(seed)
    p.rng = np.random.default_rng(seed)
    initial = layout(seed, args.start_ball_x)
    obs = env.reset(seed, initial)
    history = np.repeat(obs[None], 50, axis=0)
    control = CarryPolicy(carry, expert, approach_scale=approach_scale)
    control.commander.target = center.copy()
    mover = StartupBlend(control, .5, .4, DT)
    if mode in ('zone_instant', 'zone_envelope'):
        zone = ZoneControl(args.start_ball_x, center, half, None, 0.)
    else:
        zone = ZoneControl(args.start_ball_x, center, half, args.settle_speed, args.settle_seconds)
    if release is not None:
        release.reset()
    if hasattr(shooter, 'reset'):
        shooter.reset()
    handoff = dispatch = cause = None
    zone_seconds = 0.
    min_zone_speed = None
    rest = None
    rest_watch_from = None
    touches_at_release = None
    handoff_state = handoff_blockers = handoff_trigger = None
    entry_state = entry_blockers = None
    trace = []
    phase = 'CARRY_NAV'

    for _ in range(math.ceil(env.seconds / DT) + 1):
        now = float(p.data.time)
        ball, velocity = ball_xy(p), ball_v(p)
        speed = float(np.linalg.norm(velocity))
        if in_zone(ball, center, half):
            zone_seconds += DT
            min_zone_speed = speed if min_zone_speed is None else min(min_zone_speed, speed)
        if rest_watch_from is None and zone.first_entry is not None and release is None:
            rest_watch_from = now
        if rest is None and rest_watch_from is not None and speed < REST_SPEED and not env.touching:
            rest = dict(time_s=now, ball_xy=ball.tolist(), distance_to_center_m=float(np.linalg.norm(ball - center)),
                        in_zone=in_zone(ball, center, half))
        zone_ready = zone.observe(env)
        if zone.first_entry is not None and entry_state is None:
            entry_state = kick_state(p)
            entry_blockers = envelope.blockers(entry_state) if envelope is not None else None
        trigger = None
        if handoff is None:
            if mode == 'zone_instant' and zone_ready:
                trigger = 'zone_instant'
            elif mode == 'zone_envelope' and zone.first_entry is not None and in_zone(ball, center, half):
                state_now = kick_state(p)
                blockers_now = envelope.blockers(state_now) if envelope is not None else []
                waited = now - zone.first_entry
                if not blockers_now and speed <= args.envelope_max_ball_speed and not env.touching:
                    trigger = 'envelope_clear'
                elif waited >= args.envelope_wait_s and not env.touching:
                    trigger = 'envelope_timeout'
            elif mode not in ('zone_instant', 'zone_envelope') and zone_ready:
                trigger = 'zone_settled'
        if trigger is not None and handoff is None:
            handoff, dispatch, handoff_trigger = now, p.actions.copy(), trigger
            if hasattr(shooter, 'reset'):
                shooter.reset()
            handoff_state = kick_state(p)
            handoff_blockers = envelope.blockers(handoff_state) if envelope is not None else None
            phase = 'SHOOT'
        with torch.inference_mode():
            o, h = torch.from_numpy(obs[None]), torch.from_numpy(history[None])
            if handoff is not None:
                action = shooter(o, h)[0].numpy()
                mix = min(1., (now - handoff) / .12)
                action = (1. - mix) * dispatch + mix * action
            elif release is not None and release.released_at is not None:
                action = release.action(env, obs, now)
            else:
                action = mover(o, h)[0].numpy()
                if control.handoff_time is not None:
                    phase = 'CARRY'
                    if args.carry_gain != 1.:
                        action = args.carry_gain * action
                    if release is not None and release.check(env, now, action):
                        phase = 'REST_WAIT'
                        rest_watch_from = now
                        touches_at_release = env.touch_events
                        action = release.action(env, obs, now)
        if not trace or now - trace[-1]['t'] >= .1 - 1e-9:
            trace.append(dict(t=round(now, 3), phase=phase, ball=[round(float(v), 3) for v in ball],
                              ball_speed=round(speed, 3), robot=[round(float(v), 3) for v in root_xy(p)]))
        obs, cause = env.step(action)
        history = np.concatenate((obs[None], history[:-1]))
        if cause:
            break

    kicks = [r for r in env.physical_releases
             if handoff is not None and r['contact_start_s'] >= handoff and confirmed_kick(r)]
    first = kicks[0] if kicks else None
    last_in_zone = bool(kicks and in_zone(kicks[-1]['contact_start_ball_xy_m'], center, half))
    return dict(
        seed=seed, layout=initial, termination=cause, fell=cause == 'fall',
        # stage 1: carry into the zone
        zone_reached=zone.first_entry is not None, zone_entry_s=zone.first_entry,
        zone_entry_speed_m_s=zone.entry_speed, zone_ball_seconds=zone_seconds,
        min_zone_ball_speed_m_s=min_zone_speed,
        zone_entry_kick_state=entry_state, zone_entry_envelope_blockers=entry_blockers,
        # stage 2: settle / handoff
        release=release.info if release is not None else None,
        touches_after_release=(env.touch_events - touches_at_release) if touches_at_release is not None else None,
        ball_rest=rest, settled=handoff is not None, settle_s=handoff, handoff_trigger=handoff_trigger,
        longest_zone_settle_s=zone.peak_held,
        # stage 3: kick posture at handoff
        handoff_kick_state=handoff_state, handoff_envelope_blockers=handoff_blockers,
        # stage 4: shot
        first_kick_goalward_speed_m_s=first['goalward_speed'] if first else None,
        first_kick_horizontal_speed_m_s=float(np.linalg.norm(first['ball_velocity_m_s'][:2])) if first else None,
        first_kick_in_zone=bool(first and in_zone(first['contact_start_ball_xy_m'], center, half)),
        confirmed_kicks_after_handoff=len(kicks),
        legal_goal=cause == 'goal', zone_goal=bool(cause == 'goal' and last_in_zone),
        trace=trace,
    )


def summarize(rows):
    n = len(rows)
    blocker_counts = Counter(b for r in rows for b in (r['handoff_envelope_blockers'] or []))
    return dict(
        episodes=n,
        zone_reached=sum(r['zone_reached'] for r in rows),
        released=sum(r['release'] is not None for r in rows),
        ball_rested=sum(r['ball_rest'] is not None for r in rows),
        ball_rested_in_zone=sum(bool(r['ball_rest'] and r['ball_rest']['in_zone']) for r in rows),
        settled=sum(r['settled'] for r in rows),
        handoff_triggers=dict(Counter(r['handoff_trigger'] for r in rows if r['handoff_trigger'])),
        kicked=sum(r['confirmed_kicks_after_handoff'] > 0 for r in rows),
        kicked_in_zone=sum(r['first_kick_in_zone'] for r in rows),
        zone_goals=sum(r['zone_goal'] for r in rows),
        legal_goals=sum(r['legal_goal'] for r in rows),
        falls=sum(r['fell'] for r in rows),
        median_zone_entry_speed_m_s=med(r['zone_entry_speed_m_s'] for r in rows),
        median_rest_distance_to_center_m=med(r['ball_rest']['distance_to_center_m'] for r in rows if r['ball_rest']),
        median_first_kick_goalward_speed_m_s=med(r['first_kick_goalward_speed_m_s'] for r in rows),
        envelope_clear_at_handoff=sum(r['handoff_envelope_blockers'] == [] for r in rows),
        envelope_blocker_counts=dict(blocker_counts),
        termination=dict(Counter(r['termination'] for r in rows)),
    )


def find_envelope(path):
    if path is not None:
        return path
    return next((c for c in ENVELOPE_CANDIDATES if c.exists()), None)


def evaluate(args):
    center, half = np.asarray(args.zone_center), np.asarray(args.zone_half_size)
    if args.start_ball_x > center[0] - half[0] - .60:
        raise SystemExit('Zone must start at least 0.60 m ahead of the ball (ZoneControl progress rule)')
    if 'rest_release' in args.methods and args.friction is None:
        raise SystemExit('rest_release needs --friction (run the friction subcommand first)')
    torch.set_num_threads(args.threads)
    env = MatchEnv(args.seed, 'dribble', args.seconds)
    cfg = env.player.cfg
    carry, expert, ppo_shot = (load_actor(path, cfg) for path in (args.carry, args.expert, args.shooter))
    shooter = expert if args.shot == 'expert' else ppo_shot
    if args.shot == 'ddpg':
        saved = torch.load(args.shot_ddpg, map_location='cpu', weights_only=True)
        if saved.get('format') != FORMAT or saved.get('shooter_sha256') != sha256(args.shooter):
            raise ValueError('DDPG correction does not match the PPO shooter')
        correction = actor_model()
        correction.load_state_dict(saved['actor'])
        shooter = ShotPolicy(correction, ppo_shot)
    envelope_path = find_envelope(args.kick_envelope)
    envelope = KickEnvelope(json.loads(envelope_path.read_text())) if envelope_path else None
    fit = json.loads(args.friction.read_text()) if args.friction else None
    methods = {}
    for name in args.methods:
        release = None
        if name == 'rest_release':
            release = RestRelease(expert, fit, center, half, margin=args.release_margin,
                                  standoff=args.standoff, blend_s=args.release_blend, min_brake=args.min_brake)
        methods[name] = release
    args.output.mkdir(parents=True)
    reports = {name: [] for name in methods}
    with (args.output / 'episodes.jsonl').open('w') as stream:
        for _k, seed in enumerate(range(args.seed, args.seed + args.trials)):
            for name, release in methods.items():
                row = run_episode(env, seed, args, center, half, carry, expert, shooter, envelope, name, release,
                                  args.approach_scale)
                reports[name].append(row)
                stream.write(json.dumps(dict(method=name, **row)) + '\n')
                stream.flush()
                kick_s = f"{row['first_kick_goalward_speed_m_s']:.2f}m/s" if row['first_kick_goalward_speed_m_s'] is not None else '-'
                print(name, seed, row['termination'], 'zone' if row['zone_reached'] else '-',
                      row['handoff_trigger'] or '-', kick_s, 'ZONE_GOAL' if row['zone_goal'] else '', flush=True)
    summary = {name: summarize(rows) for name, rows in reports.items()}
    write_json(args.output / 'comparison.json', dict(
        scenario='stationary ball, dribble to zone, settle, shot; stage-wise metrics',
        zone_center_xy_m=center.tolist(), zone_half_size_xy_m=half.tolist(), start_ball_x_m=args.start_ball_x,
        seed=args.seed, trials=args.trials, seconds=args.seconds,
        settle_speed_m_s=args.settle_speed, settle_seconds=args.settle_seconds, approach_scale=args.approach_scale,
        shot=args.shot, release_margin=args.release_margin, standoff_m=args.standoff,
        release_blend_s=args.release_blend, min_brake=args.min_brake,
        friction_fit=None if fit is None else dict(c1=fit['c1'], c2=fit['c2'], rmse_m=fit['rmse_m']),
        kick_envelope=str(envelope_path) if envelope_path else None,
        carry_sha256=sha256(args.carry), shooter_sha256=sha256(args.shooter),
        ddpg_sha256=sha256(args.shot_ddpg) if args.shot == 'ddpg' else None,
        results=summary,
    ))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest='command', required=True)

    f = sub.add_parser('friction', help='Fit free-roll stopping distance')
    f.add_argument('--output', type=Path, required=True)
    f.add_argument('--speeds', type=float, nargs='+', default=[.3, .5, .7, .9, 1.1, 1.4])
    f.add_argument('--seconds', type=float, default=12.)
    f.add_argument('--seed', type=int, default=1930000)

    e = sub.add_parser('evaluate', help='Paired stage-wise evaluation')
    e.add_argument('--output', type=Path, required=True)
    e.add_argument('--methods', nargs='+', choices=('baseline', 'rest_release', 'zone_instant', 'zone_envelope'),
                   default=['zone_instant', 'zone_envelope'])
    e.add_argument('--friction', type=Path)
    e.add_argument('--zone-center', type=float, nargs=2, default=(5.5, 0.))
    e.add_argument('--zone-half-size', type=float, nargs=2, default=(.35, .35))
    e.add_argument('--start-ball-x', type=float, default=4.5)
    e.add_argument('--settle-speed', type=float, default=.40)
    e.add_argument('--settle-seconds', type=float, default=.16)
    e.add_argument('--envelope-wait-s', type=float, default=.50, help='Max wait inside zone for kick envelope before fallback shoot')
    e.add_argument('--envelope-max-ball-speed', type=float, default=.85, help='Max ball speed for envelope-clear trigger')
    e.add_argument('--carry-gain', type=float, default=1., help='Optional action gain during carry')
    e.add_argument('--approach-scale', type=float, help='Carry lookahead scale (None = original carry)')
    e.add_argument('--release-margin', type=float, default=.6, help='Predicted rest must lie in zone half-size times this')
    e.add_argument('--standoff', type=float, default=.45, help='Wait point distance behind the ball, toward own side')
    e.add_argument('--release-blend', type=float, default=.16)
    e.add_argument('--min-brake', type=float, default=.45)
    e.add_argument('--shot', choices=('ddpg', 'ppo', 'expert'), default='ddpg')
    e.add_argument('--seed', type=int, default=1890000)
    e.add_argument('--trials', type=int, default=20)
    e.add_argument('--seconds', type=float, default=14.)
    e.add_argument('--threads', type=int, default=2)
    e.add_argument('--carry', type=Path, default=ARRIVAL_CARRY)
    e.add_argument('--expert', type=Path, default=CHECKPOINT)
    e.add_argument('--shooter', type=Path, default=SHOT)
    e.add_argument('--shot-ddpg', type=Path, default=DEFAULT_DDPG)
    e.add_argument('--kick-envelope', type=Path)

    args = cli.parse_args()
    if args.command == 'friction':
        friction(args)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
