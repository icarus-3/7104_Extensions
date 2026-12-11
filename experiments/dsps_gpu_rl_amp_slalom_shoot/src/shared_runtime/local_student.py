"""Fit a phase-conditioned sensor correction around a learned motion prior."""

import argparse
import json
from pathlib import Path

import numpy as np

from student import labeled_episodes

BODY_SCALE = np.r_[np.full(22, .035), np.full(22, .60), np.full(3, .045), np.full(3, .40)]
VISION_DIM = 8 * 8 * 3


def features(body, rgb):
    body = np.asarray(body, dtype=np.float64)
    latest = body[..., -1, :] / BODY_SCALE
    lag = body[..., 0, :] / BODY_SCALE
    reduced_image = np.asarray(rgb).reshape(rgb.shape[:-3] + (8, 4, 8, 4, 3)).mean(axis=(-4, -2))
    pixels = reduced_image.reshape(rgb.shape[:-3] + (VISION_DIM,)) / 24.
    return np.concatenate((latest, .65 * lag, pixels), axis=-1)


class LocalStudent:
    """Interpolated phase experts, using encoder/IMU and RGB innovations at inference."""

    def __init__(self, path, *, gain=1., body_only=False, observed_phase=False):
        with np.load(path, allow_pickle=False) as model:
            self.phase_motor, self.phase_sensors, self.knots, self.readout = (
                model[k] for k in ("phase_motor", "phase_sensors", "knots", "readout"))
        self.gain = gain
        self.body_only = body_only
        self.observed_phase = observed_phase
        self.reset()

    def reset(self):
        self.phase_index = -1

    def estimate_phase(self, observed):
        next_phase = self.phase_index + 1
        last_phase = len(self.phase_motor) - 1
        if next_phase in (0, last_phase) or next_phase > last_phase:
            self.phase_index = min(next_phase, last_phase)
        else:
            candidates = np.arange(self.phase_index, min(next_phase + 2, last_phase + 1))
            error = self.phase_sensors[candidates] - observed
            proprio_cost = np.mean(error[:, :100] ** 2, axis=1)
            image_cost = 0. if self.body_only else .10 * np.mean(error[:, 100:] ** 2, axis=1)
            inertia = .008 * (candidates - next_phase) ** 2
            self.phase_index = int(candidates[np.argmin(proprio_cost + image_cost + inertia)])
        return float(self.phase_index)

    def act(self, seconds, body, rgb):
        observed = features(body, rgb)
        tick = (self.estimate_phase(observed) if self.observed_phase
                else float(np.clip(round(seconds * 50., 10), 0., len(self.phase_motor) - 1.)))
        lo = int(tick)
        hi = min(lo + 1, len(self.phase_motor) - 1)
        frac = tick - lo
        nominal = self.phase_motor[lo] + frac * (self.phase_motor[hi] - self.phase_motor[lo])
        expected = self.phase_sensors[lo] + frac * (self.phase_sensors[hi] - self.phase_sensors[lo])
        feature_error = (observed - expected).clip(-5., 5.)
        if self.body_only:
            feature_error[-VISION_DIM:] = 0.
        next_knot = int(np.clip(np.searchsorted(self.knots, tick, side="right"), 1, len(self.knots) - 1))
        left, right = self.knots[next_knot - 1:next_knot + 1]
        weight = (tick - left) / (right - left)
        a = feature_error @ self.readout[next_knot - 1]
        b = feature_error @ self.readout[next_knot]
        residual = (a + weight * (b - a)) * self.gain
        return nominal + residual.clip(-.25, .25)


def correction_labels(data, extra_data=(), holdout=(), success_weight=1.):
    with np.load(data / "nominal.npz", allow_pickle=False) as demo:
        base_actions = demo["motor_actions"].copy()
        base_sensors = features(demo["body"], demo["rgb"])
    episode_sets = [data, *extra_data]
    paths = [p for directory in episode_sets for p in labeled_episodes(directory)]
    accepted = {directory / row["file"] for directory in episode_sets
                for row in json.loads((directory / "index.json").read_text())
                if row["three_pole_success"]}
    corrections, observations, ticks, quality_weights = [], [], [], []
    for path in paths:
        if path.stem == "nominal" or path.stem in holdout:
            continue
        with np.load(path, allow_pickle=False) as demo:
            action = demo["motor_actions"]
            cutoff = np.flatnonzero(demo["physical"][:, 6:9].any(axis=1))
            end = len(action) if not len(cutoff) else min(len(action), int(cutoff[0] // 10) + 1)
            x = features(demo["body"][:end], demo["rgb"][:end]) - base_sensors[:end]
            y = action[:end] - base_actions[:end]
            active = (np.linalg.norm(x, axis=1) > 1e-8) & (np.linalg.norm(y, axis=1) > 1e-8)
            observations.append(x[active].clip(-5., 5.))
            corrections.append(y[active])
            ticks.append(np.flatnonzero(active))
            quality_weights.append(np.full(active.sum(), success_weight if path in accepted else 1.))
    x = np.concatenate(observations)
    y = np.concatenate(corrections)
    t = np.concatenate(ticks)
    magnitude = np.sqrt(np.mean(x[:, :100] ** 2, axis=1))
    proximity = np.concatenate(quality_weights) / (1. + (magnitude / .65) ** 2)
    return base_actions, base_sensors, x, y, t, proximity


def fit(args):
    args.out.mkdir(parents=True)
    base_actions, base_sensors, x, y, t, proximity = correction_labels(
        args.data, args.extra_data, args.holdout, args.success_weight)
    nominal = np.arange(len(base_actions), dtype=np.float64)
    # The piecewise-linear motion prior interpolates the nominal 50 Hz labels.
    knots = np.unique(np.r_[nominal[::3], nominal[-1]])
    ridge = np.eye(x.shape[1]) * args.ridge
    fitted = []
    for knot in knots:
        use = abs(t - knot) <= 12.
        local_x, local_y = x[use], y[use]
        weight = np.exp(-.5 * ((t[use] - knot) / 4.) ** 2) * proximity[use]
        numerator = local_x.T * weight
        fitted.append(np.linalg.solve(numerator @ local_x + ridge, numerator @ local_y))
    np.savez_compressed(args.out / "student.npz", phase_motor=base_actions, phase_sensors=base_sensors,
                        knots=knots, readout=np.asarray(fitted))
    summary = dict(active_train_frames=len(t), control_knots=len(knots), ridge=args.ridge,
                   model="continuous phase prior plus learned sensor feedback", held_out=args.holdout,
                   training_directories=[str(directory) for directory in (args.data, *args.extra_data)],
                   success_weight=args.success_weight)
    (args.out / "fit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=.15)
    parser.add_argument("--holdout", action="append", default=[])
    parser.add_argument("--extra-data", type=Path, action="append", default=[])
    parser.add_argument("--success-weight", type=float, default=1.)
    fit(parser.parse_args())
