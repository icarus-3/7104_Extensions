"""Run to a waypoint, receive an externally served ball, align and shoot in MuJoCo."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor'))

from q1_task.dribble import CarryPolicy
from q1_task.locomotion import MovementPolicy
from q1_task.kick_envelope import KickEnvelope, kick_state
from q1_task.shot_alignment import ShotAlignment
from q1_task.shot_audit import confirmed_kick
from q1_task.shot_recovery import (BrakeApproach, LandingGate, RECOVERY_RAMP_S, STAND_HOLD_S,
                                   STAND_SPEED_M_S, recover_action, shot_action)
from .dribble_to_shot import DEFAULT_DDPG
from .receive_and_shoot import (
    ALIGN_HOLD_STEPS, ARRIVAL_CARRY, CHECKPOINT, DT, SHOT, MatchEnv,
    ReceiveStatus, ShotReposition, alignment_blockers, load_actor, ready_to_shoot,
    sha256, write_json,
)
from .shot_ddpg import FORMAT as SHOT_FORMAT, ShotPolicy, actor_model
from .waypoint_receive import (
    ARRIVAL_HOLD, ARRIVAL_RADIUS_M, ARRIVAL_SPEED_M_S, PHASE_BLEND_S, WAYPOINT, ReceiveAssist,
    arrival_count, make_setup, run_action, serve_at_arrival,
)
from .train_receive_ppo import ReceiveCorrection, ReceivePolicy, load_receive_checkpoint

RECEIVE_CHECKPOINT = ROOT / 'logs/receive-ppo-20261204-eZzkNz/model/best.pt'


def alignment_state(player, observation):
    ball = player.data.qpos[player.ball_addr:player.ball_addr + 2]
    root = player.data.qpos[player.root_addr:player.root_addr + 2]
    c, s = observation[11:13]
    front = np.array([c, s])
    left = np.array([-s, c])
    yaw_error = math.atan2(-ball[1], 7. - ball[0]) - math.atan2(s, c)
    return dict(ball_front_m=float(front @ (ball - root)), ball_left_m=float(left @ (ball - root)),
                heading_error_rad=math.atan2(math.sin(yaw_error), math.cos(yaw_error)),
                ball_speed_m_s=float(np.linalg.norm(player.data.qvel[player.ball_vel_addr:player.ball_vel_addr + 2])))



def run(env, seed, waypoint, expert, carry, shooter, correction, *, start_at_waypoint=False, shot_transition_seconds=.20, stable_shot=False, on_frame=None, shot_recovery=True, fast_legs=False, active_braking=True, brake_distance=.48, kick_envelope=None):
    p = env.player
    p.rng = np.random.default_rng(seed)
    setup, pass_speed = make_setup(seed, waypoint)
    if start_at_waypoint:
        setup["robot_xy"] = waypoint.tolist()
    obs = env.reset(seed, setup)
    history = np.repeat(obs[None], 50, axis=0)
    receiver = CarryPolicy(carry, expert)
    navigation_history = None
    reposition = ShotReposition(expert)
    alignment_motor = MovementPolicy(expert, angle=.45)
    alignment_controller = ShotAlignment(expert, kick_envelope) if kick_envelope is not None else None
    alignment_modes = Counter()
    alignment_trace = []
    orbit_stats = None
    receive_trace = []
    intercept_trace = []
    intercepts = []
    intercept_hold = 0.
    lost_frames = 0
    pursuit_samples = []
    landing = LandingGate(p)
    receive_assist = ReceiveAssist(expert, landing.feet)
    recovery_switch_state = None
    reception = ReceiveStatus()
    if correction is not None:
        correction.reset()
    phase = 'RUN'
    phases = {'RUN': 0.}
    phase_started = 0.
    arrival_hold = alignment_hold = 0
    transition_action = p.actions.copy()
    minimum_waypoint_error = float('inf')
    alignment_checks = Counter()
    served_velocity = None
    alignment_initial = None
    shooting_initial = None
    waypoint_error_at_pass = None
    cause = None
    minimum_in_zone_speed = None
    root_vel = int(p.model.jnt_dofadr[p.root_joint])
    legs = [i for i, name in enumerate(p.cfg['asset']['dof_names'])
            if any(joint in name for joint in ('hip', 'knee', 'ankle'))]
    release = None
    release_root = None
    speeds_after_shot = []
    stand_hold = 0
    releases_checked = 0
    recovery_reason = None
    best_envelope_blockers = None
    best_envelope_state = None
    shot_timeout_s = kick_envelope.shot_timeout_s if kick_envelope else 1.20
    brake = None
    settling_at = None
    settling_action = None

    def switch(next_phase, now):
        nonlocal phase, phase_started, transition_action
        phase = next_phase
        phase_started = now
        phases.setdefault(phase, now)
        transition_action = p.actions.copy()

    def record_pursuit():
        ball = p.data.qpos[p.ball_addr:p.ball_addr + 2]
        offset = ball - p.data.qpos[p.root_addr:p.root_addr + 2]
        velocity = p.data.qvel[root_vel:root_vel + 2]
        robot_speed = float(np.linalg.norm(velocity))
        ball_speed = float(np.linalg.norm(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr + 2]))
        bearing = math.atan2(offset[1], offset[0])
        yaw = math.atan2(float(obs[12]), float(obs[11]))

        def angle_from_ball(angle):
            return math.degrees(ShotAlignment.wrap(angle - bearing))

        command = alignment_controller.intercept_heading if phase == 'INTERCEPT' else None
        pursuit_samples.append(dict(
            time_s=float(p.data.time), phase=phase, ball_speed_m_s=ball_speed,
            robot_speed_m_s=robot_speed, ball_distance_m=float(np.linalg.norm(offset)),
            ball_bearing_from_body_deg=-angle_from_ball(yaw),
            command_bearing_from_ball_deg=angle_from_ball(command) if command is not None else None,
            velocity_bearing_from_ball_deg=angle_from_ball(math.atan2(velocity[1], velocity[0]))
            if robot_speed >= .05 else None,
        ))

    if on_frame is not None:
        on_frame(env, phase, None)
    for _ in range(math.ceil(env.seconds / DT) + 1):
        now = float(p.data.time)
        root = p.data.qpos[p.root_addr:p.root_addr + 2]
        delta = waypoint - root
        distance = float(np.linalg.norm(delta))
        moving = float(np.linalg.norm(p.data.qvel[root_vel:root_vel + 2]))
        if phase == 'RUN':
            minimum_waypoint_error = min(minimum_waypoint_error, distance)
            if distance <= ARRIVAL_RADIUS_M:
                minimum_in_zone_speed = moving if minimum_in_zone_speed is None else min(minimum_in_zone_speed, moving)
            arrival_hold = arrival_count(arrival_hold, distance, moving, obs)
            if arrival_hold >= ARRIVAL_HOLD:
                served_velocity = serve_at_arrival(env, root, pass_speed)
                waypoint_error_at_pass = distance
                switch('RECEIVE', now)
        if phase == 'RECEIVE' and (not receive_trace or now - receive_trace[-1]['time_s'] >= .10):
            receive_trace.append(dict(time_s=now, first_foot_contact_s=env.first_touch, **kick_state(p)))
        if phase == 'RECEIVE' and alignment_controller is not None:
            receive_assist.observe(env, now)

        received = phase == 'RECEIVE' and reception.time is not None and not receive_assist.avoid_frames and (
            not receive_assist.avoidance_steps or reception.held >= .12
        )
        if received or (phase == 'INTERCEPT' and intercept_hold >= .12):
            if phase == 'INTERCEPT':
                intercepts[-1]['reacquired_at_s'] = now
                alignment_controller = ShotAlignment(expert, kick_envelope)
            switch('ALIGN', now)
            alignment_initial = alignment_initial or alignment_state(p, obs)

        align_active = False
        if phase == 'ALIGN':
            blockers = alignment_blockers(env)
            alignment = alignment_state(p, obs)
            # The incoming ball can finish level with the feet. Permit a
            # small negative longitudinal offset while retaining the other
            # stance/contact, heading, and ball-speed gates.
            if ('ball_outside_front_window' in blockers and not stable_shot and
                    -.05 <= alignment['ball_front_m'] <= .75 and abs(alignment['ball_left_m']) <= .32):
                blockers.remove('ball_outside_front_window')
            if stable_shot and moving > .25:
                blockers.append('body_moving')
            ready = ready_to_shoot(env)
            hold_steps = ALIGN_HOLD_STEPS
            if kick_envelope is not None:
                state = kick_state(p)
                ball = p.data.qpos[p.ball_addr:p.ball_addr + 2]
                ball_velocity = p.data.qvel[p.ball_vel_addr:p.ball_vel_addr + 2]
                alignment_controller.plan(
                    obs[None], root, ball, ball_velocity, p.data.qvel[root_vel:root_vel + 2],
                )
                lost_frames = lost_frames + 1 if alignment_controller.reacquire else 0
                if lost_frames >= 6:
                    intercepts.append(dict(start_s=now, distance_m=state['distance'],
                                           ball_speed_m_s=alignment['ball_speed_m_s'],
                                           peak_robot_speed_m_s=moving,
                                           min_distance_m=state['distance'], max_distance_m=state['distance'],
                                           final_distance_m=state['distance'], max_distance_closed_m=0.,
                                           predicted_distance_m=alignment_controller.predicted_radius))
                    alignment_controller.intercept_history = None
                    alignment_controller.intercept_heading_correction = 0.
                    intercept_hold = 0.
                    lost_frames = 0
                    switch('INTERCEPT', now)
                mode = alignment_controller.mode
                alignment_modes[mode] += 1
                if phase == 'ALIGN' and mode == 'orbit':
                    radius = state['distance']
                    angle = math.degrees(alignment_controller.orbit_angle)
                    if orbit_stats is None:
                        orbit_stats = dict(first_angle_deg=angle, minimum_angle_deg=angle,
                                           min_radius_m=radius, max_radius_m=radius, frames_in_band=0, frames=0)
                    orbit_stats['last_angle_deg'] = angle
                    orbit_stats['minimum_angle_deg'] = min(orbit_stats['minimum_angle_deg'], angle)
                    orbit_stats['min_radius_m'] = min(orbit_stats['min_radius_m'], radius)
                    orbit_stats['max_radius_m'] = max(orbit_stats['max_radius_m'], radius)
                    orbit_stats['frames'] += 1
                    orbit_stats['frames_in_band'] += int(
                        ShotAlignment.ORBIT_INNER_RADIUS_M <= radius <= ShotAlignment.ORBIT_OUTER_RADIUS_M)
                blockers = kick_envelope.blockers(state)
                if mode != 'approach':
                    blockers.append('alignment_route')
                if (not alignment_trace or mode != alignment_trace[-1]['mode'] or
                        now - alignment_trace[-1]['time_s'] >= .20):
                    alignment_trace.append(dict(
                        time_s=now, mode=mode, root_xy=root.tolist(), ball_xy=ball.tolist(),
                        target_xy=alignment_controller.target.tolist(),
                        orbit_center_xy=alignment_controller.orbit_center.tolist(),
                        radial_speed_m_s=alignment_controller.radial_speed,
                        predicted_distance_m=alignment_controller.predicted_radius,
                        radial_correction_m=alignment_controller.radial_correction,
                        orbit_angle_deg=math.degrees(alignment_controller.orbit_angle) if mode == 'orbit' else None,
                        fast_arc=bool(mode == 'orbit' and alignment_controller.fast_arc),
                        orbit_pursuit=bool(mode == 'orbit' and alignment_controller.orbit_pursuit),
                        **state,
                    ))
                if alignment['ball_speed_m_s'] > kick_envelope.ball_speed_limit:
                    blockers.append('ball_rolling')
                if 'unstable_support_or_ball_contact' in alignment_blockers(env):
                    blockers.append('unstable_support_or_ball_contact')
                if best_envelope_blockers is None or len(blockers) < len(best_envelope_blockers):
                    best_envelope_blockers = blockers.copy()
                    best_envelope_state = state
                ready = state['height'] > .30
                hold_steps = kick_envelope.hold_steps
            else:
                align_active = reposition.defer_shot(env, now, ready)
            alignment_checks.update(blockers)
            alignment_hold = alignment_hold + 1 if phase == 'ALIGN' and ready and not blockers and not align_active else 0
            if alignment_hold >= hold_steps:
                shooting_initial = alignment_state(p, obs)
                shooting_initial['root_speed_m_s'] = moving
                if kick_envelope is not None:
                    shooting_initial.update(state)
                    dx, dy, opening = kick_envelope.prediction(state)
                    shooting_initial.update(predicted_ball_xy_m=[dx, dy], radial_opening_m_s=opening)
                    support, _ = landing.measure(p)
                    shooting_initial['grounded_feet'] = sorted(p.model.body(body).name for body in support)
                    ball_xyz = p.data.qpos[p.ball_addr:p.ball_addr+3]
                    shooting_initial['foot_relative_to_ball_xyz_m'] = {
                        p.model.body(body).name: (p.data.xpos[body] - ball_xyz).tolist()
                        for body in sorted(landing.feet)
                    }
                    shooting_initial['signed_expert_range_mismatches'] = kick_envelope.expert_range_mismatches(state)
                switch('SHOOT', now)
                reset_shooter = getattr(shooter, 'reset', None)
                if reset_shooter is not None:
                    reset_shooter()

        if phase == 'SHOOT' and shot_recovery:
            timed_out = release is None and now - phases['SHOOT'] >= shot_timeout_s
            if release is not None or timed_out:
                elapsed = now - (release['time_s'] if release else phases['SHOOT'])
                safe_to_brake = landing.ready(p, obs, elapsed) if active_braking else elapsed >= .12
            else:
                safe_to_brake = False
            if safe_to_brake:
                recovery_reason = 'release_landed' if release is not None else 'shot_timeout_landed'
                _, recovery_switch_state = landing.measure(p)
                recovery_switch_state['elapsed_s'] = elapsed
                switch('POST_KICK_RECOVER', now)
                if active_braking:
                    brake = BrakeApproach(expert, root, obs, transition_action, brake_distance)
                else:
                    settling_at, settling_action = now, transition_action.copy()
        if phase == 'POST_KICK_RECOVER':
            if settling_at is None and moving <= .20 and obs[2] < -.93:
                settling_at, settling_action = now, p.actions.copy()
            standing = (settling_at is not None and now - settling_at >= RECOVERY_RAMP_S and
                        moving <= STAND_SPEED_M_S and obs[2] < -.90)
            stand_hold = stand_hold + 1 if standing else 0
            if stand_hold * DT + 1e-9 >= STAND_HOLD_S:
                switch('STAND', now)

        with torch.inference_mode():
            observation = torch.from_numpy(obs[None])
            observation_history = torch.from_numpy(history[None])
            if phase == 'RUN':
                action, navigation_history = run_action(expert, obs, delta, waypoint, navigation_history)
                if start_at_waypoint:
                    action = np.zeros(22, dtype=np.float32)
            elif phase == 'SHOOT':
                action = shooter(observation, observation_history)[0].numpy()
            elif phase in ('POST_KICK_RECOVER', 'STAND'):
                if settling_at is None:
                    action = brake.action(root, obs, now - phases[phase])
                else:
                    action = recover_action(settling_action, obs, now - settling_at)
            elif phase == 'INTERCEPT':
                ball = p.data.qpos[p.ball_addr:p.ball_addr + 2]
                velocity = p.data.qvel[p.ball_vel_addr:p.ball_vel_addr + 2]
                action = alignment_controller.intercept(
                    observation, root, ball, velocity, p.data.qvel[root_vel:root_vel + 2],
                )
                if not intercept_trace or now - intercept_trace[-1]['time_s'] >= .20:
                    intercept_trace.append(dict(
                        time_s=now, robot_xy=root.tolist(), ball_xy=ball.tolist(),
                        target_xy=alignment_controller.target.tolist(), distance_m=float(np.linalg.norm(ball - root)),
                        heading_correction_deg=math.degrees(alignment_controller.intercept_heading_correction),
                        ball_speed_m_s=float(np.linalg.norm(velocity)), robot_speed_m_s=moving,
                    ))
            elif phase == 'ALIGN' and alignment_controller is not None:
                action = alignment_controller.action(observation, root)
            else:
                action = receiver(observation, observation_history)[0].numpy()
                if phase == 'ALIGN':
                    if align_active:
                        action = reposition.action(env, obs, action, now)
                    elif blockers:
                        ball = p.data.qpos[p.ball_addr:p.ball_addr + 2]
                        goal_heading = math.atan2(-ball[1], 7. - ball[0])
                        c, s = math.cos(goal_heading), math.sin(goal_heading)
                        forward = np.array([c, s])
                        behind = ball - .38 * forward
                        offset = behind - root
                        heading = math.atan2(offset[1], offset[0]) if np.linalg.norm(offset) > .24 else goal_heading
                        action = alignment_motor.drive(observation, heading, braking=.85)[0].numpy()
                    else:
                        action = p.actions.copy()
                if phase == 'RECEIVE' and correction is not None:
                    action = correction.apply(obs, history, now - phases['RECEIVE'], action)
                if phase == 'RECEIVE' and alignment_controller is not None:
                    action = receive_assist.apply(env, obs, observation, action)

            if now >= 7. - 1.e-8:
                record_pursuit()

            elapsed = now - phase_started
            if phase == 'SHOOT' and fast_legs:
                action = shot_action(transition_action, action, elapsed, leg_indices=legs,
                                     upper_body_s=shot_transition_seconds, leg_s=.08)
            elif phase not in ('POST_KICK_RECOVER', 'STAND'):
                duration = shot_transition_seconds if phase == 'SHOOT' else PHASE_BLEND_S
                blend = min(1., elapsed / duration)
                action = (1. - blend) * transition_action + blend * action
        obs, cause = env.step(action)
        if phase == 'SHOOT' and release is None:
            for candidate in env.physical_releases[releases_checked:]:
                if candidate['contact_start_s'] >= phases['SHOOT'] and confirmed_kick(candidate):
                    release = candidate
                    release_root = p.data.qpos[p.root_addr:p.root_addr + 2].copy()
                    break
        releases_checked = len(env.physical_releases)
        if release is not None:
            speeds_after_shot.append(float(np.linalg.norm(p.data.qvel[root_vel:root_vel + 2])))
        history = np.concatenate((obs[None], history[:-1]), axis=0)
        if phase == 'RECEIVE':
            reception.update(env)
        elif phase == 'INTERCEPT':
            measured_speed = float(np.linalg.norm(p.data.qvel[root_vel:root_vel + 2]))
            intercepts[-1]['peak_robot_speed_m_s'] = max(
                intercepts[-1]['peak_robot_speed_m_s'], measured_speed,
            )
            offset = p.data.qpos[p.ball_addr:p.ball_addr + 2] - p.data.qpos[p.root_addr:p.root_addr + 2]
            ball_distance = float(np.linalg.norm(offset))
            chase = intercepts[-1]
            chase['final_distance_m'] = ball_distance
            chase['min_distance_m'] = min(chase['min_distance_m'], ball_distance)
            chase['max_distance_m'] = max(chase['max_distance_m'], ball_distance)
            chase['max_distance_closed_m'] = max(chase['max_distance_closed_m'], chase['max_distance_m'] - ball_distance)
            toward_ball = float(p.data.qvel[root_vel:root_vel + 2] @ offset) / max(ball_distance, 1.e-6)
            intercepts[-1]['peak_robot_toward_ball_m_s'] = max(
                intercepts[-1].get('peak_robot_toward_ball_m_s', 0.), toward_ball,
            )
            ball_speed = float(np.linalg.norm(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr + 2]))
            ready = (not env.touching and env.base.ball_distance() <= .65
                     and ball_speed <= .35 and measured_speed <= .40)
            intercept_hold = intercept_hold + DT if ready else 0.
        if on_frame is not None:
            on_frame(env, phase, cause)
        if cause:
            break

    shots = [kick for kick in env.physical_releases
             if kick['contact_start_s'] >= phases.get('SHOOT', math.inf) and confirmed_kick(kick)]
    shot_after_handoff = bool(shots)
    release_speeds = [float(np.linalg.norm(shot['ball_velocity_m_s'])) for shot in shots]
    final_speed = float(np.linalg.norm(p.data.qvel[root_vel:root_vel + 2]))
    standing_at_terminal = ('STAND' in phases and cause != 'fall' and
                            final_speed <= STAND_SPEED_M_S and obs[2] < -.90)
    alignment_contacts = [
        kick for kick in env.physical_releases
        if phases.get('ALIGN', math.inf) <= kick['contact_start_s'] < phases.get('SHOOT', math.inf)
        and not any(entry['start_s'] <= kick['contact_start_s'] < entry.get('reacquired_at_s', math.inf)
                    for entry in intercepts)
    ]
    half_second_trace = []
    if pursuit_samples:
        record_pursuit()
        for time_s in np.arange(7., float(p.data.time) + 1.e-7, .50):
            half_second_trace.append(min(pursuit_samples, key=lambda row: abs(row['time_s'] - time_s)))
        if half_second_trace[-1]['time_s'] < pursuit_samples[-1]['time_s'] - .5 * DT:
            half_second_trace.append(pursuit_samples[-1])
    return dict(seed=seed, initial=setup, waypoint_xy_m=waypoint.tolist(),
                waypoint_min_error_m=minimum_waypoint_error, waypoint_error_at_pass_m=waypoint_error_at_pass, slowest_speed_in_arrival_zone_m_s=minimum_in_zone_speed,
                served_velocity_xy_m_s=served_velocity, phases=phases, termination=cause,
                first_foot_contact_s=env.first_touch, alignment_blockers=dict(alignment_checks), alignment_at_receive=alignment_initial, alignment_at_shot=shooting_initial,
                terminal_time_s=float(p.data.time), recovery_reason=recovery_reason,
                recovery_switch_state=recovery_switch_state, alignment_modes=dict(alignment_modes),
                orbit_stats=orbit_stats,
                best_envelope_blockers=best_envelope_blockers, best_envelope_state=best_envelope_state,
                alignment_trace=alignment_trace, alignment_contacts=alignment_contacts,
                intercepts=intercepts, intercept_trace=intercept_trace, avoidance_steps=receive_assist.avoidance_steps,
                receive_guard_trace=receive_assist.guard_trace, pursuit_half_second_trace=half_second_trace,
                receive_assist_steps=receive_assist.assist_steps, confirmed_release_count=len(shots),
                confirmed_release_speeds_m_s=release_speeds,
                foot_contact_count=len(env.foot_contact_events), receive_trace=receive_trace,
                standing_at_terminal=bool(standing_at_terminal),
                shot_to_contact_s=(release['contact_start_s']-phases['SHOOT']) if release else None,
                shot_release_speed_m_s=release_speeds[0] if shots else None,
                post_shot_final_speed_m_s=speeds_after_shot[-1] if speeds_after_shot else None,
                post_shot_observed_s=float(p.data.time - release['time_s']) if release else None,
                post_shot_final_drift_m=float(np.linalg.norm(p.data.qpos[p.root_addr:p.root_addr+2] - release_root)) if release else None,
                reposition=reposition.report(), confirmed_shot_after_handoff=shot_after_handoff,
                sequence_goal=bool(cause == 'goal' and shot_after_handoff),
                physical_releases=env.physical_releases)


def summarize(rows):
    release_speeds = [speed for row in rows for speed in row['confirmed_release_speeds_m_s']]
    first_speeds = [row['shot_release_speed_m_s'] for row in rows if row['shot_release_speed_m_s'] is not None]
    return dict(episodes=len(rows), arrived_and_served=sum('RECEIVE' in row['phases'] for row in rows),
                controlled=sum('ALIGN' in row['phases'] for row in rows),
                aligned_for_shot=sum('SHOOT' in row['phases'] for row in rows),
                confirmed_shots=sum(row['confirmed_shot_after_handoff'] for row in rows),
                confirmed_release_count=sum(row['confirmed_release_count'] for row in rows),
                mean_release_speed_m_s=float(np.mean(release_speeds)) if release_speeds else None,
                mean_first_release_speed_m_s=float(np.mean(first_speeds)) if first_speeds else None,
                falls=sum(row['termination'] == 'fall' for row in rows),
                stood_after_confirmed_shot=sum(
                    row['standing_at_terminal'] and row['confirmed_shot_after_handoff'] for row in rows),
                goals_before_stand=sum(row['sequence_goal'] and 'STAND' not in row['phases'] for row in rows),
                sequence_goals=sum(row['sequence_goal'] for row in rows),
                entered_recovery=sum('POST_KICK_RECOVER' in row['phases'] for row in rows),
                stood=sum('STAND' in row['phases'] for row in rows),
                fell_after_shot=sum(row['termination']=='fall' and row['confirmed_shot_after_handoff'] for row in rows),
                termination=dict(Counter(row['termination'] for row in rows)))


def load_models(seed, receive_checkpoint=RECEIVE_CHECKPOINT):
    torch.set_num_threads(2)
    env = MatchEnv(seed, 'dribble', 16.)
    cfg = env.player.cfg
    expert, carry, base_shooter = (load_actor(path, cfg) for path in (CHECKPOINT, ARRIVAL_CARRY, SHOT))
    shot_saved = torch.load(DEFAULT_DDPG, map_location='cpu', weights_only=True)
    if shot_saved.get('format') != SHOT_FORMAT or shot_saved.get('shooter_sha256') != sha256(SHOT):
        raise ValueError('DDPG correction does not match the base shot controller')
    shot_actor = actor_model()
    shot_actor.load_state_dict(shot_saved['actor'], strict=True)
    shot = ShotPolicy(shot_actor, base_shooter)
    state = load_receive_checkpoint(receive_checkpoint)
    policy = ReceivePolicy().eval()
    policy.load_state_dict(state['policy'], strict=True)
    correction = ReceiveCorrection(policy, cfg['asset']['dof_names'], scale=state['scale'])

    return env, expert, carry, base_shooter, shot, correction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--receive-checkpoint', type=Path, default=RECEIVE_CHECKPOINT)
    parser.add_argument('--waypoint', nargs=2, type=float, default=WAYPOINT)
    parser.add_argument('--start-at-waypoint', action='store_true', help='Isolate the receiving and shooting stages')
    parser.add_argument('--trials', '--episodes', type=int, default=12)
    parser.add_argument('--kick-envelope', type=Path, help='Measured expert envelope JSON')
    parser.add_argument('--shot-blend', nargs='+', type=float, default=[.20],
                        help='Full-action transition durations in seconds for expert-handoff')
    parser.add_argument('--seed', type=int, default=1921000)
    parser.add_argument('--compare', choices=['receive', 'shooter', 'shot-transition', 'shot-stability', 'recovery', 'expert-handoff'], default='receive',
                        help='Change one component at a time across matched episodes')
    args = parser.parse_args()
    waypoint = np.asarray(args.waypoint)
    if args.trials < 1 or args.seed < 0 or not np.isfinite(waypoint).all() or not (
        -5. < waypoint[0] < 5.5 and abs(waypoint[1]) < 4.
    ):
        parser.error('Provide positive trials, a nonnegative seed and room to start and serve around the waypoint')
    if args.compare == 'expert-handoff' and args.kick_envelope is None:
        parser.error('--compare expert-handoff needs --kick-envelope')
    blend_ms = [round(seconds * 1000) for seconds in args.shot_blend
                if math.isfinite(seconds) and .02 <= seconds <= 1.]
    if len(set(blend_ms)) != len(args.shot_blend):
        parser.error('Provide distinct shot blend durations between 0.02 and 1 second')
    if args.compare != 'expert-handoff' and args.shot_blend != [.20]:
        parser.error('--shot-blend requires --compare expert-handoff')
    envelope = KickEnvelope(json.loads(args.kick_envelope.read_text()), predict_ball=True) if args.kick_envelope else None
    env, expert, carry, base_shooter, shot, correction = load_models(args.seed, args.receive_checkpoint)

    args.output.mkdir(parents=True, exist_ok=False)
    if args.compare == 'expert-handoff':
        arms = [(name if len(blend_ms) == 1 else f'{name}_{milliseconds:03d}ms',
                 controller, correction, seconds, False)
                for milliseconds, seconds in zip(blend_ms, args.shot_blend)
                for name, controller in [('expert_shot', expert), ('ddpg_shot', shot)]]
    elif args.compare == 'shooter':
        arms = [('ppo_shot', base_shooter, correction, .20, False), ('ddpg_shot', shot, correction, .20, False)]
    elif args.compare == 'shot-transition':
        arms = [('standard_transition', shot, correction, .20, False),
                ('slower_transition', shot, correction, .40, False)]
    elif args.compare == 'shot-stability':
        arms = [('original_gate', shot, correction, .20, False),
                ('stable_stance_gate', shot, correction, .20, True)]
    elif args.compare == 'recovery':
        arms = [('original', shot, correction, .20, False),
                ('recover_only', shot, correction, .20, False),
                ('active_brake', shot, correction, .20, False),
                ('fast_legs_and_recover', shot, correction, .20, False)]
    else:
        arms = [('base_receive', shot, None, .20, False), ('ppo_receive', shot, correction, .20, False)]
    groups = {method: [] for method, *_ in arms}
    with (args.output / 'episodes.jsonl').open('x') as stream:
        for seed in range(args.seed, args.seed + args.trials):
            for method, shooting_controller, adjustment, transition_seconds, stable_shot in arms:
                result = run(env, seed, waypoint, expert, carry, shooting_controller, adjustment,
                             start_at_waypoint=args.start_at_waypoint,
                             shot_transition_seconds=transition_seconds, stable_shot=stable_shot,
                             shot_recovery=method != 'original',
                             fast_legs=method == 'fast_legs_and_recover',
                             active_braking=method != 'recover_only', kick_envelope=envelope)
                groups[method].append(result)
                stream.write(json.dumps(dict(method=method, **result)) + '\n')
                stream.flush()
                if result['intercepts']:
                    initial_speed = result['alignment_at_receive']['ball_speed_m_s']
                    peak_speed = max(row['peak_robot_speed_m_s'] for row in result['intercepts'])
                    print(f"{method} seed={seed} ALIGN ball={initial_speed:.3f} m/s "
                          f"INTERCEPT peak robot={peak_speed:.3f} m/s", flush=True)
    summary = {name: summarize(rows) for name, rows in groups.items()}
    write_json(args.output / 'comparison.json', dict(
        waypoint_xy_m=waypoint.tolist(), seed=args.seed, results=summary,
        kick_envelope_path=str(args.kick_envelope.resolve()) if envelope else None,
        kick_envelope_sha256=sha256(args.kick_envelope) if envelope else None,
        expert_handoff_parameters=dict(
            geometry_padding=envelope.padding, absolute_state_caps=envelope.maximum,
            target_dx=envelope.target_dx, target_dy=envelope.target_dy, ball_speed_limit=envelope.ball_speed_limit,
            hold_seconds=envelope.hold_steps * DT, shot_timeout_seconds=envelope.shot_timeout_s,
            relative_vx_range=[-envelope.maximum_closing_speed, envelope.maximum_opening_speed],
            maximum_lateral_relative_speed=envelope.maximum_lateral_relative_speed,
            prediction_lead_seconds=envelope.lead_seconds,
            maximum_radial_opening_speed=envelope.maximum_radial_opening_speed,
            alignment_safe_radius_m=ShotAlignment.SAFE_RADIUS_M,
            alignment_orbit_radius_m=ShotAlignment.ORBIT_RADIUS_M,
            alignment_retreat_clearance_m=ShotAlignment.RETREAT_CLEARANCE_M,
            alignment_orbit_lookahead_seconds=ShotAlignment.ORBIT_LOOKAHEAD_S,
            alignment_orbit_drift_speed_m_s=ShotAlignment.ORBIT_DRIFT_SPEED_M_S,
        ) if envelope else None,
        recovery={method: ('disabled' if method == 'original' else
                           'neutral_blend' if method == 'recover_only' else 'active_brake')
                  for method, *_ in arms},
        shot_leg_blend_seconds={method: .08 if method == 'fast_legs_and_recover' else seconds
                                for method, _, _, seconds, _ in arms},
        navigation_command_goal_tracks_waypoint=True,
        start_at_waypoint=args.start_at_waypoint, comparison=args.compare,
        shot_transition_seconds={method: seconds for method, _, _, seconds, _ in arms},
        shot_gates={method: {'minimum_ball_front_m': .12 if stable else -.05,
                             'maximum_root_speed_m_s': .25 if stable else None}
                    for method, _, _, _, stable in arms},
        arrival_radius_m=ARRIVAL_RADIUS_M, arrival_speed_limit_m_s=ARRIVAL_SPEED_M_S,
        arrival_hold_s=ARRIVAL_HOLD * DT, alignment_min_ball_front_m=-.05,
        scope='MuJoCo paired waypoint drill; true-state gates and one externally scripted rolling pass per arrived episode',
        receive_sha256=sha256(args.receive_checkpoint), carry_sha256=sha256(ARRIVAL_CARRY),
        shot_ddpg_sha256=sha256(DEFAULT_DDPG), base_shot_sha256=sha256(SHOT),
    ))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
