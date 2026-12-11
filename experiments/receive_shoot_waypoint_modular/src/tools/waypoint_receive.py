"""Shared arrival, serve, and receive controls for waypoint runs and training."""
import math

import mujoco
import numpy as np
import torch

from q1_task.kick_envelope import kick_state
from q1_task.locomotion import MovementPolicy

DT = .02
PHASE_BLEND_S = .20

WAYPOINT = np.array([3.3, 0.])
ARRIVAL_RADIUS_M = .25
ARRIVAL_SPEED_M_S = .35
ARRIVAL_HOLD = 3


def make_setup(seed, waypoint):
    rng = np.random.default_rng(seed)
    start = waypoint + [rng.uniform(-1.10, -.90), rng.uniform(-.13, .13)]
    ball = waypoint + [rng.uniform(1.10, 1.27), rng.uniform(-.08, .08)]
    return dict(robot_xy=start.tolist(), ball_xy=ball.tolist(),
                yaw=float(rng.uniform(-.05, .05)), cohort='waypoint_then_incoming_pass'), float(rng.uniform(.52, .70))


def serve(env, target, speed):
    """One scripted external pass after arrival, with rolling spin and no pose reset."""
    p = env.player
    ball_xy = p.data.qpos[p.ball_addr:p.ball_addr + 2]
    direction = target - ball_xy
    velocity = speed * direction / np.linalg.norm(direction)
    radius = p.model.geom_size[env.base.ball_geom, 0]
    adr = p.ball_vel_addr
    p.data.qvel[adr:adr + 6] = [*velocity, 0., -velocity[1] / radius, velocity[0] / radius, 0.]
    env.previous_ball_velocity = velocity.copy()
    mujoco.mj_forward(p.model, p.data)
    return velocity.tolist()


def run_action(expert, obs, delta, waypoint, previous_history):
    observation = torch.from_numpy(obs[None])
    heading = math.atan2(float(obs[12]), float(obs[11]))
    forward = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-forward[1], forward[0]])
    relative = delta + [.42, 0.]
    command = observation.clone()
    command[0, 6:9] = torch.as_tensor(
        [max(.25, float(forward @ relative)), float(left @ relative), 1.],
        dtype=command.dtype,
    )
    goal_shift = waypoint - WAYPOINT
    command[0, 9:11] += torch.as_tensor(
        [float(forward @ goal_shift), float(left @ goal_shift)], dtype=command.dtype,
    )
    frame = command[0]
    history = (frame.repeat(50, 1) if previous_history is None
               else torch.cat((frame[None], previous_history[:-1]), dim=0))
    return expert(command, history[None])[0].numpy(), history


def arrival_count(previous, distance, speed, obs):
    settled = distance <= ARRIVAL_RADIUS_M and speed <= ARRIVAL_SPEED_M_S and obs[2] < -.85
    return previous + 1 if settled else 0


def serve_at_arrival(env, root, speed):
    return serve(env, root.copy() + [.25, .04], speed)


def intercept_pass(state, observation, motor, action):
    dx, dy = state['dx'], state['dy']
    if state['relative_vx'] >= -.35:
        return None
    # Keep turning into a wide pass once the correction has started.
    right_wide = (motor.current_command == 'wide_pass' or
                  (state['vy'] > .13 and state['relative_vy'] < .08) or
                  (dx > .90 and dy < -.43 and abs(state['heading_error']) < .52))
    if .25 <= dx <= .56 and dy > .16:
        turn, share, braking, label = 1., .35, .80, 'near_pass'
    elif .45 <= dx <= 1.20 and dy < -.16 and right_wide:
        turn, share, braking, label = 1.6, .90, .20, 'wide_pass'
    else:
        return None
    lead_y = dy + .15 * state['relative_vy']
    yaw = math.atan2(float(observation[0, 12]), float(observation[0, 11]))
    heading = yaw + turn * math.atan2(lead_y, dx)
    adjustment = motor.drive(observation, heading, braking=braking, label=label)[0].numpy()
    return (1. - share) * action + share * adjustment


def foot_ball_gap(player, feet):
    ball = player.data.qpos[player.ball_addr:player.ball_addr + 3]
    bounds = np.asarray(player.cfg['asset']['foot_collision_bounds'])
    gaps = []
    for foot in feet:
        rotation = player.data.xmat[foot].reshape(3, 3)
        local = (ball - player.data.xpos[foot]) @ rotation
        gaps.append(np.linalg.norm(local - np.clip(local, *bounds)) - player.cfg['rewards']['ball_radius'])
    return float(min(gaps))


class ReceiveAssist:
    def __init__(self, expert, feet):
        self.motor = MovementPolicy(expert, angle=.48, target_distance=.70)
        self.feet = feet
        self.last_gap = None
        self.avoid_frames = 0
        self.guard_trace = []
        self.assist_steps = 0
        self.avoidance_steps = 0

    def observe(self, env, now):
        gap = foot_ball_gap(env.player, self.feet)
        closing = (self.last_gap - gap) / DT if self.last_gap is not None else 0.
        self.last_gap = gap
        incoming = kick_state(env.player)
        forward_closing = -incoming['relative_vx']
        contact_time = max(0., incoming['dx'] - .075) / max(forward_closing, 1.e-6)
        side_at_contact = incoming['dy'] + contact_time * incoming['relative_vy']
        predicted_hit = (0. < incoming['dx'] < .45 and incoming['vx'] > .30
                         and forward_closing > .12 and contact_time <= .35
                         and abs(side_at_contact) < .085)
        near_hit = (env.first_touch is not None and not env.touching and gap < .04
                    and 0. < incoming['dx'] < .13 and abs(incoming['dy']) < .085
                    and incoming['vx'] > .30 and (closing > .12 or forward_closing > .10))
        if predicted_hit or near_hit:
            self.avoid_frames = max(self.avoid_frames, 3)
            self.guard_trace.append(dict(
                time_s=now, foot_gap_m=gap, closing_m_s=closing,
                relative_vx_m_s=incoming['relative_vx'],
                estimated_contact_s=contact_time if forward_closing > .12 else None,
                predicted_hit=bool(predicted_hit),
            ))

    def apply(self, env, obs, observation, action):
        if env.first_touch is None:
            adjusted = intercept_pass(kick_state(env.player), observation, self.motor, action)
            if adjusted is not None:
                action = adjusted
                self.assist_steps += 1
        if self.avoid_frames:
            action = .88 * action + .12 * np.clip(-.20 * obs[35:57], -.10, .10)
            self.avoid_frames -= 1
            self.avoidance_steps += 1
        return action
