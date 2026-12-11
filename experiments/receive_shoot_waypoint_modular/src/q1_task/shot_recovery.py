"""Action handoff and one-way recovery shared by the free-play and course policies."""

import numpy as np
import torch

FOLLOW_THROUGH_S = .12
RECOVERY_RAMP_S = .52
STAND_SPEED_M_S = .15
STAND_HOLD_S = .16


def shot_action(previous, proposed, elapsed, *, leg_indices, upper_body_s=.20, leg_s=.08):
    """Blend leg targets faster while maintaining the original upper-body ramp."""
    blend = np.full(22, np.clip(elapsed / upper_body_s, 0., 1.))
    blend[leg_indices] = np.clip(elapsed / leg_s, 0., 1.)
    return previous + blend * (proposed - previous)


def recover_action(previous, observation, elapsed):
    """Ease into the runtime's neutral joint targets with joint damping."""
    fraction = float(np.clip(elapsed / RECOVERY_RAMP_S, 0., 1.))
    blend = fraction * fraction * (3. - 2. * fraction)
    # Inputs 35:57 are measured joint velocities scaled by 0.1 in Q1.
    neutral = np.clip(-.20 * observation[35:57], -.10, .10)
    return (1. - blend) * previous + blend * neutral


class BrakeApproach:
    """Ask the expert to approach a fixed virtual target after ball release."""

    def __init__(self, actor, robot_xy, observation, previous_action, distance=.48):
        self.actor = actor
        self.target = robot_xy + distance * np.asarray(observation[11:13])
        self.previous = previous_action.copy()
        self.history = None

    def action(self, robot_xy, observation, elapsed):
        c, s = map(float, observation[11:13])
        rotation = np.array([[c, s], [-s, c]])
        command = observation.copy()
        command[6:8] = rotation @ (self.target - robot_xy)
        command[8] = 1.
        command[9:11] = rotation @ (self.target + [3.9, 0.] - robot_xy)
        frame = torch.from_numpy(command)
        self.history = (frame.repeat(50, 1) if self.history is None
                        else torch.cat((frame[None], self.history[:-1])))
        proposed = self.actor(frame[None], self.history[None])[0].numpy()
        fraction = float(np.clip(elapsed / .22, 0., 1.))
        return (1. - fraction) * self.previous + fraction * proposed


class LandingGate:
    """Hold the incoming policy through foot recovery before changing the gait."""

    minimum_follow_through_s = .36
    maximum_switch_speed_m_s = .78
    maximum_switch_angular_speed_rad_s = 2.8

    def __init__(self, player):
        model = player.model
        floor = model.geom('floor').id
        feet = {model.body(name).id for name in player.cfg['asset']['foot_names']}
        self.floor = floor
        self.foot_by_geom = {g: int(model.geom_bodyid[g]) for g in range(model.ngeom)
                             if model.geom_bodyid[g] in feet}
        self.root_vel = int(model.jnt_dofadr[player.root_joint])
        self.feet = feet
        self.reset()

    def reset(self):
        self.seen_support = set()
        self.stable_frames = 0

    def measure(self, player):
        data = player.data
        support = {
            self.foot_by_geom[g] for contact in data.contact
            if contact.dist <= 0 and contact.efc_address >= 0 and self.floor in contact.geom
            for g in contact.geom if g in self.foot_by_geom
        }
        vel = data.qvel[self.root_vel:self.root_vel + 6]
        state = dict(support_feet=len(support), speed_m_s=float(np.linalg.norm(vel[:2])),
                     angular_speed_rad_s=float(np.linalg.norm(vel[3:])))
        return support, state

    def ready(self, player, observation, elapsed):
        support, state = self.measure(player)
        self.seen_support.update(support)
        eligible = (elapsed >= self.minimum_follow_through_s and support and
                    self.seen_support == self.feet and
                    state['speed_m_s'] <= self.maximum_switch_speed_m_s and
                    state['angular_speed_rad_s'] <= self.maximum_switch_angular_speed_rad_s and
                    observation[2] < -.90)
        self.stable_frames = self.stable_frames + 1 if eligible else 0
        return self.stable_frames >= 3
