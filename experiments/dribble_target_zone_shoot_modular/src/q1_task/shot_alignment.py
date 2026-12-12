"""Plan a clearance arc, face the goal, then approach the shot straight on."""

import math

import numpy as np
import torch

from .locomotion import MovementPolicy


class ShotAlignment:
    SAFE_RADIUS_M = .58
    ORBIT_RADIUS_M = .78
    ORBIT_OUTER_RADIUS_M = .90
    ORBIT_INNER_RADIUS_M = .68
    ORBIT_SEGMENT_RAD = .35
    ORBIT_GUIDE_RADIUS_M = .68
    FAST_ORBIT_BRAKE = .05
    HEADING_LIMIT_RAD = .62
    RETREAT_CLEARANCE_M = .64
    ORBIT_LOOKAHEAD_S = .40
    ORBIT_DRIFT_SPEED_M_S = .18
    REACQUIRE_DISTANCE_M = .78
    REACQUIRE_LOOKAHEAD_S = .45
    REACQUIRE_MAX_LOOKAHEAD_S = 2.8
    REACQUIRE_CLOSING_SPEED_M_S = 1. / 3.

    def __init__(self, expert, envelope):
        self.motor = MovementPolicy(expert, angle=.62)
        self.expert = expert
        self.envelope = envelope
        self.steering = 0.
        self.braking = .56
        self.bypass_side = None
        self.mode = 'orbit'
        self.approach_history = None
        self.retreat_history = None
        self.retreat_with_turn = False
        self.orbited = False
        self.facing_frames = 0
        self.target = None
        self.radial_speed = 0.
        self.radial_correction = 0.
        self.reacquire = False
        self.intercept_history = None
        self.intercept_heading_correction = 0.
        self.orbit_segment_angle = None

    @staticmethod
    def wrap(angle):
        return math.atan2(math.sin(angle), math.cos(angle))

    def plan(self, observation, root, ball, ball_velocity, root_velocity=None):
        heading = math.atan2(-ball[1], 7. - ball[0])
        forward = np.array([math.cos(heading), math.sin(heading)])
        left = np.array([-forward[1], forward[0]])
        self.lateral_ball_speed = abs(float(ball_velocity @ left))
        self.orbit_pursuit = self.lateral_ball_speed >= self.ORBIT_DRIFT_SPEED_M_S
        lookahead = self.ORBIT_LOOKAHEAD_S if self.orbit_pursuit else .15
        predicted = ball + lookahead * ball_velocity
        self.orbit_center = predicted
        radial = root - ball
        longitudinal = float(radial @ forward)
        lateral = float(radial @ left)
        radius = float(np.linalg.norm(radial))
        yaw = math.atan2(float(observation[0, 12]), float(observation[0, 11]))
        heading_error = abs(self.wrap(heading - yaw))
        current_offset = root - ball
        behind = float(current_offset @ forward) <= -.18 and abs(float(current_offset @ left)) <= .30
        staged = longitudinal <= -.48 and abs(lateral) <= .26 and radius >= self.SAFE_RADIUS_M - .06
        # If the receiver is already behind the ball and facing the goal, a
        # detour would move the support feet away from an otherwise usable pose.
        current_radius = float(np.linalg.norm(current_offset))
        self.approach_speed_scale = 1.
        if root_velocity is not None:
            projected = current_offset + .30 * (root_velocity - ball_velocity)
            projected_depth = -float(projected @ forward)
            self.approach_speed_scale = float(np.clip((projected_depth - .09) / .06, .35, 1.))
        current_direction = current_offset / max(current_radius, 1.e-6)
        relative_velocity = -ball_velocity if root_velocity is None else root_velocity - ball_velocity
        self.radial_speed = float(relative_velocity @ current_direction)
        self.predicted_radius = float(np.linalg.norm(current_offset + self.ORBIT_LOOKAHEAD_S * relative_velocity))
        ball_opening_speed = -float(ball_velocity @ current_direction)
        # A fast outward step by itself is a route-tracking error. Reacquire
        # when the ball contributes to the separation, even below 0.35 m/s.
        body_forward = np.array([math.cos(yaw), math.sin(yaw)])
        root_speed = float(np.linalg.norm(root_velocity)) if root_velocity is not None else 0.
        self.reacquire = (root_speed <= .32 and float(-current_direction @ body_forward) > -.25
                          and max(current_radius, self.predicted_radius) >= self.REACQUIRE_DISTANCE_M
                          and self.radial_speed > .12
                          and ball_opening_speed > max(.10, .70 * self.radial_speed))
        self.radial_correction = 0.
        needs_clearance = not behind or heading_error > self.HEADING_LIMIT_RAD
        retreating = self.mode == 'retreat' and current_radius < self.RETREAT_CLEARANCE_M
        if retreating or (current_radius < self.SAFE_RADIUS_M and needs_clearance):
            if self.mode != 'retreat':
                self.retreat_with_turn = current_radius < .24
            self.mode = 'retreat'
            self.orbit_segment_angle = None
            self.facing_frames = 0
            self.bypass_side = None
            direction = current_offset / current_radius if current_radius > 1.e-6 else -forward
            self.target = ball + self.RETREAT_CLEARANCE_M * direction
            self.heading_frame = (heading, forward, yaw)
            return
        facing = behind and heading_error <= self.HEADING_LIMIT_RAD
        if facing:
            self.facing_frames += 1
        else:
            self.facing_frames = 0
        if self.facing_frames >= 2 or (self.mode == 'approach' and behind and heading_error <= .65):
            self.bypass_side = None
            self.mode = 'approach'
            self.orbit_segment_angle = None
            self.target = ball + .15 * ball_velocity - self.envelope.target_dx * forward - self.envelope.target_dy * left
        elif staged or (behind and heading_error <= self.HEADING_LIMIT_RAD + .10):
            self.bypass_side = None
            self.mode = 'face_goal'
            self.orbit_segment_angle = None
            self.target = root.copy()
        else:
            self.mode = 'orbit'
            self.orbited = True
            theta = math.atan2(lateral, longitudinal)
            if self.bypass_side is None:
                self.bypass_side = 1. if lateral >= 0. else -1.
            self.orbit_angle = abs(self.wrap(math.pi - theta))
            self.fast_arc = self.orbit_angle > math.radians(60)
            # Keep a segment until it is almost reached. The clearance test
            # bounds the chord even if the robot drifts inward on entry.
            clearance_step = math.acos(float(np.clip(self.SAFE_RADIUS_M / max(radius, self.SAFE_RADIUS_M), 0., 1.)))
            if (self.orbit_segment_angle is None or
                    self.bypass_side * self.wrap(self.orbit_segment_angle - theta) < .08):
                self.orbit_segment_angle = theta + self.bypass_side * min(
                    self.ORBIT_SEGMENT_RAD, clearance_step, self.orbit_angle)
            segment_angle = self.orbit_segment_angle
            segment_direction = math.cos(segment_angle) * forward + math.sin(segment_angle) * left
            tangent = self.bypass_side * np.array([-current_direction[1], current_direction[0]])
            tangential = max(0., float((self.ORBIT_RADIUS_M * segment_direction - radial) @ tangent))
            projected_radius = current_radius + .30 * self.radial_speed
            self.radial_correction = float(np.clip(
                1.25 * (self.ORBIT_RADIUS_M - projected_radius), -.52, .38))
            if projected_radius > self.ORBIT_OUTER_RADIUS_M or projected_radius < self.ORBIT_INNER_RADIUS_M:
                tangential *= .40
            segment = (root + max(.06, tangential) * tangent
                       + self.radial_correction * current_direction + .16 * ball_velocity)

            # Blend the bounded segment with the previous rolling-ball guide.
            # Sending the segment alone to the expert changed its gait and
            # caused larger outward excursions on the VM retest.
            guide_radial = root - predicted
            guide_radius = max(float(np.linalg.norm(guide_radial)), self.SAFE_RADIUS_M)
            guide_theta = math.atan2(float(guide_radial @ left), float(guide_radial @ forward))
            guide_step = min(.50, math.acos(self.SAFE_RADIUS_M / guide_radius),
                             abs(self.wrap(math.pi - guide_theta)))
            guide_theta += self.bypass_side * guide_step
            guide_direction = math.cos(guide_theta) * forward + math.sin(guide_theta) * left
            guide_correction = float(np.clip(
                1.2 * (self.ORBIT_GUIDE_RADIUS_M - current_radius) - .42 * self.radial_speed, -.10, .34))
            guide = predicted + self.ORBIT_GUIDE_RADIUS_M * guide_direction + guide_correction * current_direction
            self.target = .5 * (segment + guide)
        self.heading_frame = (heading, forward, yaw)

    def intercept(self, observation, root, ball, ball_velocity, root_velocity):
        yaw = math.atan2(float(observation[0, 12]), float(observation[0, 11]))
        # Look farther ahead when the gap needs more than a short step to
        # close. Keep the near-ball prediction short for the next handoff.
        gap = float(np.linalg.norm(ball - root))
        lead = float(np.clip((gap - .42) / self.REACQUIRE_CLOSING_SPEED_M_S,
                             self.REACQUIRE_LOOKAHEAD_S, self.REACQUIRE_MAX_LOOKAHEAD_S))
        self.target = ball + lead * ball_velocity
        delta = self.target - root
        distance = float(np.linalg.norm(delta))
        target_heading = math.atan2(delta[1], delta[0])
        # Feedback uses the direction of travel once the gait is moving.
        # Smoothing avoids chasing the lateral velocity of a single step.
        correction = 0.
        if np.linalg.norm(root_velocity) > .18 and root_velocity @ delta > 0.:
            travel_heading = math.atan2(root_velocity[1], root_velocity[0])
            correction = float(np.clip(.75 * self.wrap(target_heading - travel_heading), -.48, .48))
        self.intercept_heading_correction += float(np.clip(
            .20 * (correction - self.intercept_heading_correction), -.035, .035))
        self.intercept_heading = self.wrap(target_heading + self.intercept_heading_correction)
        bearing = self.wrap(self.intercept_heading - yaw)
        local_direction = np.array([math.cos(bearing), math.sin(bearing)])
        command = observation[0].clone()
        near_distance = max(1.35, distance + .35)
        command[6:8] = torch.as_tensor(near_distance * local_direction)
        command[8] = 1.
        command[9:11] = torch.as_tensor((distance + 3.9) * local_direction)
        previous = self.intercept_history
        if previous is None:
            previous = command.repeat(50, 1)
        self.intercept_history = torch.cat((command[None], previous[:-1]))
        return self.expert(command[None], self.intercept_history[None])[0].numpy()

    def action(self, observation, root):
        heading, forward, yaw = self.heading_frame
        offset = self.target - root
        distance = float(np.linalg.norm(offset))
        if self.mode == 'retreat':
            # Supply the radial displacement in body coordinates while the
            # virtual goal keeps a fixed heading for the clearance maneuver.
            self.approach_history = None
            if self.retreat_with_turn:
                away = math.atan2(offset[1], offset[0])
                return self.motor.drive(observation, away, braking=.80)[0].numpy()
            front = np.array([math.cos(yaw), math.sin(yaw)])
            frame = np.stack((front, [-front[1], front[0]]))
            command = observation[0].clone()
            command[6:8] = torch.as_tensor(frame @ (offset * (.65 / max(distance, 1.e-6))))
            command[8] = 1.
            command[9:11] = torch.as_tensor(frame @ (2. * forward))
            self.retreat_history = (command.repeat(50, 1) if self.retreat_history is None
                                    else torch.cat((command[None], self.retreat_history[:-1])))
            return self.expert(command[None], self.retreat_history[None])[0].numpy()

        self.retreat_history = None
        if self.mode == 'approach':
            # Walk toward a virtual target that ends at the shooting pose.
            # Keep actual ball measurements in the later shooting history.
            left = np.array([-math.sin(yaw), math.cos(yaw)])
            front = np.array([math.cos(yaw), math.sin(yaw)])
            frame = np.stack((front, left))
            command = observation[0].clone()
            advance = float(np.clip(offset @ forward, -.15, .50))
            side = offset - (offset @ forward) * forward
            # After circling, keep the walking command active through the last
            # step. A direct reception uses the shorter stopping command.
            gait_lead = .48 * self.approach_speed_scale if self.orbited else .26
            command[6:8] = torch.as_tensor(frame @ ((advance + gait_lead) * forward + .55 * side))
            command[8] = 1.
            command[9:11] = torch.as_tensor(frame @ (offset + 3.9 * forward))
            self.approach_history = (command.repeat(50, 1) if self.approach_history is None
                                     else torch.cat((command[None], self.approach_history[:-1])))
            return self.expert(command[None], self.approach_history[None])[0].numpy()

        self.approach_history = None
        desired = heading if self.mode == 'face_goal' else math.atan2(offset[1], offset[0])
        error = self.wrap(desired - yaw)
        steering = float(np.clip(1.2*error - .12*float(observation[0, 5]), -.62, .62))
        self.steering += float(np.clip(steering - self.steering, -.035, .035))
        braking = .90 if self.mode == 'face_goal' else float(np.clip(.77 - .55 * distance, .25, .72))
        if self.mode == 'orbit' and self.orbit_angle >= math.radians(45):
            braking = self.FAST_ORBIT_BRAKE
        self.braking += float(np.clip(braking - self.braking, -.025, .025))
        return self.motor.command_action(observation, self.steering, self.braking)[0].numpy()
