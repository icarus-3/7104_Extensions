"""Recurrent, proprioceptive student for fixed-start Q1 dribbling under pushes."""

from pathlib import Path

import numpy as np

BODY_SCALE = np.r_[np.full(22, .035), np.full(22, .60), np.full(3, .045), np.full(3, .40)]
COEFFICIENTS = 8


class PushStudent:
    """A bounded network on encoder and IMU innovations around the nominal gait."""

    def __init__(self, source, *, acceleration=True):
        if isinstance(source, (str, Path)):
            with np.load(source, allow_pickle=False) as checkpoint:
                source = dict(checkpoint)
        self.motor = source["motor"]
        self.body_ref = source["body_ref"]
        self.neural_jacobian = source["neural_jacobian"]
        self.balance_jacobian = source["balance_jacobian"]
        self.root_jacobian = source.get("root_jacobian")
        self.reference_rotation = source.get("reference_rotation")
        self.gains = source["gains"].copy()
        if not acceleration:
            self.gains[6:8] = 0.
            self.root_jacobian = None
        self.reset()

    def reset(self):
        self.phase = 0
        self.accel_impulse = np.zeros(2)
        self.phase_adjustment = 0.
        self.root_velocity_error = np.zeros(3)
        self.root_position_error = np.zeros(3)
        self.heading_error = 0.

    def act(self, body):
        tick = min(self.phase, len(self.motor) - 1)
        self.phase += 1
        current = body[-1].astype(float) - self.body_ref[tick, -1]
        lag = body[0].astype(float) - self.body_ref[tick, 0]
        accel = current[50:52].clip(-4., 4.)
        self.accel_impulse = (.92 * self.accel_impulse + .02 * accel).clip(-.08, .08)

        w = self.gains
        sensory = np.r_[current[:50] / BODY_SCALE, .65 * lag[:50] / BODY_SCALE].clip(-5., 5.)
        predicted = w[0] * (self.neural_jacobian[tick] @ sensory)
        predicted += w[1] * (self.balance_jacobian[tick] @ current[:50])
        predicted -= w[2] * current[:22] + w[3] * current[22:44]

        pitch = .62 * current[44] + .045 * current[48]
        roll = -.62 * current[45] + .045 * current[47]
        fore = .018 * accel[0] + .85 * self.accel_impulse[0]
        side = .018 * accel[1] + .85 * self.accel_impulse[1]
        predicted[[4, 10]] += w[4] * pitch + w[6] * fore
        predicted[[5, 11]] += w[5] * roll + w[7] * side
        predicted[[0, 6]] -= .35 * (w[4] * pitch + w[6] * fore)
        predicted[[1, 7]] -= .35 * (w[5] * roll + w[7] * side)

        if len(w) > COEFFICIENTS and w[8] != 0.:
            first, last = max(0, tick - 1), min(len(self.motor) - 1, tick + 1)
            slope = (self.body_ref[last, -1, :50] - self.body_ref[first, -1, :50]) / BODY_SCALE / 2.
            pose = current[:50] / BODY_SCALE
            slope[22:44] *= .28
            pose[22:44] *= .28
            phase_error = float(pose @ slope / (.12 + slope @ slope))
            self.phase_adjustment = float(np.clip(.63 * self.phase_adjustment + .37 * phase_error, -.7, .7))
            derivative = (self.motor[last] - self.motor[first]) / 2.
            predicted += float(w[8]) * self.phase_adjustment * derivative

        if self.root_jacobian is not None and tick < 365:
            self.heading_error = float(np.clip(.98 * self.heading_error + .02 * current[49], -.12, .12))
            tilt = np.array([-current[45], current[44], self.heading_error])
            nominal_accel = self.body_ref[tick, -1, 50:53]
            body_accel = current[50:53] + np.cross(tilt, nominal_accel)
            global_accel = self.reference_rotation[tick] @ body_accel.clip(-3., 3.)
            self.root_velocity_error = (.92 * self.root_velocity_error + .02 * global_accel).clip(-.14, .14)
            self.root_position_error = (.97 * self.root_position_error + .02 * self.root_velocity_error).clip(-.065, .065)
            estimated = np.r_[w[9] * self.root_position_error, w[10] * self.root_velocity_error,
                              w[11] * self.heading_error]
            early_gate = float(np.clip((365 - tick) / 30., 0., 1.))
            predicted += early_gate * (self.root_jacobian[tick] @ estimated)

        return self.motor[tick] + .085 * np.tanh(predicted / .085)
