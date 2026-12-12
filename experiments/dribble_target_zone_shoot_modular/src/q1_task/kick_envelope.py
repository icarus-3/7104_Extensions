"""State features shared by the expert trace and MuJoCo shooting handoff."""

import math

import numpy as np


def kick_state(player):
    p = player
    root = p.data.qpos[p.root_addr:p.root_addr + 7]
    ball = p.data.qpos[p.ball_addr:p.ball_addr + 2]
    w, x, y, z = root[3:]
    roll = math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
    pitch = math.asin(float(np.clip(2 * (w*y - z*x), -1, 1)))
    yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    c, s = math.cos(yaw), math.sin(yaw)
    frame = np.array([[c, s], [-s, c]])
    dx, dy = frame @ (ball - root[:2])
    addr = p.model.jnt_dofadr[p.root_joint]
    vx, vy = frame @ p.data.qvel[addr:addr + 2]
    angular_velocity = p.data.qvel[addr + 3:addr + 6]
    ball_vx, ball_vy = frame @ p.data.qvel[p.ball_vel_addr:p.ball_vel_addr+2]
    heading = math.atan2(-ball[1], 7. - ball[0]) - yaw
    return {key: float(value) for key, value in dict(
        dx=dx, dy=dy, distance=np.hypot(dx, dy), vx=vx, vy=vy,
        speed=np.hypot(vx, vy), wx=angular_velocity[0], wy=angular_velocity[1],
        wz=angular_velocity[2], angular_speed=np.linalg.norm(angular_velocity),
        pitch=pitch, roll=roll, heading_error=math.atan2(math.sin(heading), math.cos(heading)),
        height=root[2], relative_vx=ball_vx-vx, relative_vy=ball_vy-vy,
    ).items()}


class KickEnvelope:
    """Measured pre-contact geometry and conservative handoff limits."""

    SPATIAL = ('dx', 'dy', 'distance')
    DYNAMIC = ('vx', 'vy', 'wx', 'wy', 'wz', 'pitch', 'roll', 'heading_error')

    def __init__(self, report, *, predict_ball=False):
        source = report['statistics']['pre_contact']
        if report['successful'] < 3 or not report['onset_to_contact_s']:
            raise ValueError('Expected at least three successful expert traces and measured swing timing')
        self.source = source
        # The 20 ms hold samples can lie just outside an observed 5-episode range.
        self.padding = {'dx': .025, 'dy': .025, 'distance': .025}
        self.maximum = {key: max(abs(source[key]['min']), abs(source[key]['max']))
                        for key in self.DYNAMIC + ('speed', 'angular_speed')}
        self.maximum['heading_error'] += .03
        # Relative closing speed guards the actual space available for the swing.
        self.maximum_closing_speed = 1.25
        self.maximum_opening_speed = .65
        self.maximum_lateral_relative_speed = .85
        self.target_dx = source['dx']['median']
        self.target_dy = source['dy']['median']
        self.ball_speed_limit = .60 if predict_ball else .75
        self.predict_ball = predict_ball
        self.lead_seconds = .22
        self.maximum_radial_opening_speed = .26
        # Budget for entry into the measured 0.3–0.5 s preparation window
        # and observed swing duration, with one extra control frame.
        self.shot_timeout_s = .50 + max(report['onset_to_contact_s']) + .02
        self.hold_steps = 3

    def blockers(self, state):
        blocked = []
        for key in self.SPATIAL:
            lower = self.source[key]['min'] - self.padding[key]
            upper = self.source[key]['max'] + self.padding[key]
            if not lower <= state[key] <= upper:
                blocked.append(key)
        blocked.extend(key for key, limit in self.maximum.items() if abs(state[key]) > limit)
        if not -self.maximum_closing_speed <= state['relative_vx'] <= self.maximum_opening_speed:
            blocked.append('relative_vx')
        if abs(state['relative_vy']) > self.maximum_lateral_relative_speed:
            blocked.append('relative_vy')
        if self.predict_ball:
            dx, dy, radial_opening = self.prediction(state)
            if not .10 <= dx <= self.source['dx']['max'] + self.padding['dx']:
                blocked.append('predicted_dx')
            if not self.source['dy']['min'] - .04 <= dy <= self.source['dy']['max'] + .04:
                blocked.append('predicted_dy')
            if radial_opening > self.maximum_radial_opening_speed:
                blocked.append('ball_opening')
        return blocked

    def prediction(self, state):
        dx, dy = state['dx'], state['dy']
        vx, vy = state['relative_vx'], state['relative_vy']
        return dx + self.lead_seconds * vx, dy + self.lead_seconds * vy, (
            (dx * vx + dy * vy) / max(state['distance'], 1.e-9)
        )

    def expert_range_mismatches(self, state):
        return [key for key in self.DYNAMIC
                if not self.source[key]['min'] <= state[key] <= self.source[key]['max']]
