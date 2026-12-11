"""Privileged training teacher and supervised data generation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

import mujoco
import numpy as np

from sim import Pulse, Q1Runner, ROOT, Sensors, compact_score, episode

REFERENCE = ROOT / "assets/full-course-147.npz"


def state_error(model, reference_q, reference_v, data):
    error = np.empty(2 * model.nv)
    mujoco.mj_differentiatePos(model, error[:model.nv], 1., reference_q, data.qpos)
    error[model.nv:] = data.qvel - reference_v
    return error


def linearize_chunk(arguments):
    first, last, folder, central = arguments
    runner = Q1Runner(folder / f"plant-{first:03d}")
    with np.load(REFERENCE, allow_pickle=False) as archive:
        controls, offset = archive["motor_actions"], archive["offset"]
    runner.reset(offset)
    model, baseline = runner.env.m, runner.env.d
    before = mujoco.MjData(model)
    ndof = model.nv
    state_dims = 2 * ndof
    sensitivity = np.zeros((last - first, state_dims, state_dims + model.nu))
    basis = np.eye(ndof)
    trial = mujoco.MjData(model)
    for tick, action in enumerate(controls[:last]):
        if tick >= first:
            mujoco.mj_copyData(before, model, baseline)
        runner.step(action)
        if tick < first:
            continue
        runner.env.d = trial
        for column in range(state_dims + model.nu):
            # The ball is spherical. Its absolute orientation does not affect contact.
            if runner.ballv + 3 <= column < runner.ballv + 6:
                sensitivity[tick - first, column, column] = 1.
                continue
            signs = (-1., 1.) if central else (1.,)
            for sign in signs:
                mujoco.mj_copyData(trial, model, before)
                if column < ndof:
                    epsilon = 4e-4 if central else 2e-5
                    mujoco.mj_integratePos(model, trial.qpos, basis[column], epsilon * sign)
                    perturbed = action
                elif column < state_dims:
                    epsilon = 3e-3 if central else 1e-4
                    trial.qvel[column - ndof] += epsilon * sign
                    perturbed = action
                else:
                    epsilon = 3e-3 if central else 2e-4
                    perturbed = action.copy()
                    perturbed[column - state_dims] += epsilon * sign
                runner.step(perturbed)
                sensitivity[tick - first, :, column] += sign * state_error(
                    model, baseline.qpos, baseline.qvel, trial) / (epsilon * len(signs))
        runner.env.d = baseline
    print(f"Linearized controls {first}–{last - 1}", flush=True)
    return sensitivity


def tracking_gains(sensitivity):
    # MuJoCo's tangent vector orders root (6), joints (22), ball (6), then speeds.
    ndof = sensitivity.shape[1] // 2
    q_cost = np.r_[[7., 7., 9., 8., 8., 5.], np.full(22, 1.4), [12., 12., .5, 0., 0., 0.]]
    v_cost = np.r_[[.8, .8, .35, .15, .15, .2], np.full(22, .016), [.85, .85, .15, .012, .012, .012]]
    cost = np.diag(np.r_[q_cost, v_cost])
    control_cost = np.diag(np.r_[np.full(12, .22), np.full(10, .5)])
    carry = 3. * cost
    gains = np.empty((len(sensitivity), 22, 2 * ndof))
    for tick in reversed(range(len(sensitivity))):
        dynamics = sensitivity[tick]
        a, b = dynamics[:, :2 * ndof], dynamics[:, 2 * ndof:]
        discounted = .96 * carry
        feedback = np.linalg.solve(control_cost + b.T @ discounted @ b, b.T @ discounted @ a)
        closed_loop = a - b @ feedback
        carry = cost + feedback.T @ control_cost @ feedback + closed_loop.T @ discounted @ closed_loop
        carry = (carry + carry.T) / 2.
        gains[tick] = feedback
    if not np.isfinite(gains).all():
        raise ValueError("Non-finite tracking gains")
    return gains


class FeedbackTeacher:
    """Teacher only. Reads the simulator state for training targets and controls."""

    def __init__(self, runner, path):
        self.runner = runner
        with np.load(REFERENCE, allow_pickle=False) as archive:
            self.qpos, self.qvel, self.actions, self.offset = (
                archive[key] for key in ("qpos", "qvel", "motor_actions", "offset"))
        with np.load(path, allow_pickle=False) as model:
            self.gains = model["gain"]

    def __call__(self, tick, observation):
        env = self.runner.env
        delta = state_error(env.m, self.qpos[tick], self.qvel[tick], env.d)
        if np.max(np.abs(delta)) < 1e-12:
            return self.actions[tick].copy()
        return self.actions[tick] - np.clip(self.gains[tick] @ delta, -.30, .30)


class PredictiveTeacher(FeedbackTeacher):
    """Select privileged targets by rolling candidate corrections through the real plant."""

    def __init__(self, runner, path, *, horizon=3):
        super().__init__(runner, path)
        self.horizon = horizon
        self.trial = mujoco.MjData(runner.env.m)
        self.scales = np.r_[[.045, .045, .045, .07, .07, .09], np.full(22, .11),
                            [.035, .035, .12, np.inf, np.inf, np.inf],
                            [.35, .35, .45, 1.4, 1.4, 1.4], np.full(22, 2.9),
                            [.20, .20, .40, 8., 8., 8.]]

    def __call__(self, tick, observation):
        runner = self.runner
        env = runner.env
        model, actual = env.m, env.d
        delta = state_error(model, self.qpos[tick], self.qvel[tick], actual)
        nominal = self.actions[tick]
        if np.max(np.abs(delta)) < 1e-12:
            return nominal.copy()
        feedback = (-self.gains[tick] @ delta).clip(-.28, .28)
        damping = (-.65 * delta[6:28] - .085 * delta[model.nv + 6:model.nv + 28]).clip(-.20, .20)
        candidates = [np.zeros(22), .25 * feedback, .60 * feedback, feedback,
                      .5 * damping, damping, .4 * feedback + .7 * damping]
        best_loss = np.inf
        best = nominal
        env.d = self.trial
        try:
            for change in candidates:
                mujoco.mj_copyData(self.trial, model, actual)
                loss = .12 * np.sum((change / .15) ** 2)
                for n in range(min(self.horizon, len(self.actions) - tick)):
                    k = tick + n
                    if n == 0:
                        command = nominal + change
                    else:
                        error = state_error(model, self.qpos[k], self.qvel[k], self.trial)
                        command = self.actions[k] - (.30 * (self.gains[k] @ error)).clip(-.18, .18)
                    physical = runner.step(command)["physical"]
                    error = state_error(model, self.qpos[k + 1], self.qvel[k + 1], self.trial)
                    loss += (0.55 + .25 * n) * np.sum((error / self.scales) ** 2)
                    loss += 100. * (physical[:, 6:9].any(axis=0).sum())
                    if loss >= best_loss:
                        break
                if loss < best_loss:
                    best_loss = loss
                    best = nominal + change
        finally:
            env.d = actual
        return best.copy()


def training_cases():
    cases = [("nominal", (0., 0.), None)]
    for magnitude in (.00025, .001):
        for axis in (0, 1):
            for sign in (-1, 1):
                delta = [0., 0.]
                delta[axis] = sign * magnitude
                cases.append((f"offset-{magnitude}-{axis}-{sign}", tuple(delta), None))
    for tick, target, delta in ((72, "pelvis", (.003, .001)), (172, "ball", (.002, -.002)),
                                (262, "pelvis", (.003, -.002)), (345, "ball", (.003, .002)),
                                (430, "pelvis", (.003, .001)), (503, "ball", (.002, -.002))):
        for sign in (-1, 1):
            cases.append((f"{target}-{tick}-{sign}", (0., 0.),
                          Pulse(tick, target, tuple(sign * x for x in delta))))
    return cases


def late_training_cases():
    cases = [("nominal", (0., 0.), None)]
    conditions = ((427, "pelvis", (.0007, -.0007)), (455, "ball", (.001, -.001)),
                  (478, "pelvis", (.001, .0008)), (496, "ball", (.0014, -.001)),
                  (503, "ball", (.002, -.002)), (510, "pelvis", (.0013, -.001)),
                  (525, "ball", (.001, .0012)), (552, "pelvis", (.0012, -.001)),
                  (563, "ball", (.0015, -.001)))
    for tick, target, delta in conditions:
        for sign in (-1, 1):
            cases.append((f"{target}-{tick}-{sign}", (0., 0.),
                          Pulse(tick, target, tuple(sign * x for x in delta))))
    return cases


def collect(args):
    args.out.mkdir(parents=True)
    runner = Q1Runner(args.out / "plant")
    teacher_class = PredictiveTeacher if args.predictive else FeedbackTeacher
    teacher = teacher_class(runner, args.gain)
    sensors = Sensors(runner) if args.camera else None
    index = []
    try:
        cases = late_training_cases() if args.bank == "late" else training_cases()
        for name, delta, pulse in cases[:args.cases]:
            trace = episode(runner, teacher.offset + delta, teacher,
                            sensors=sensors, pulse=pulse, record=args.camera,
                            stop_on_fall=True)
            result = compact_score(trace)
            result.update(case=name, start_offset_delta_m=delta,
                          pulse=None if pulse is None else asdict(pulse))
            if args.camera:
                result["file"] = f"{name}.npz"
                np.savez_compressed(args.out / result["file"], **trace)
            index.append(result)
            (args.out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
            print(name, result["paired_crossings"], result["three_pole_success"], result["first_fall_s"], flush=True)
    finally:
        if sensors is not None:
            sensors.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("linearize")
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--workers", type=int, default=8)
    fit.add_argument("--central", action="store_true")
    data = commands.add_parser("collect")
    data.add_argument("--out", type=Path, required=True)
    data.add_argument("--gain", type=Path, required=True)
    data.add_argument("--cases", type=int, default=len(training_cases()))
    data.add_argument("--camera", action="store_true")
    data.add_argument("--predictive", action="store_true")
    data.add_argument("--bank", choices=("initial", "late"), default="initial")
    args = parser.parse_args()
    if args.command == "collect":
        collect(args)
        return
    args.out.mkdir(parents=True)
    with np.load(REFERENCE, allow_pickle=False) as archive:
        edges = np.linspace(0, len(archive["motor_actions"]), args.workers + 1, dtype=int)
    chunks = [(first, last, args.out, args.central)
              for first, last in zip(edges[:-1], edges[1:], strict=True)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        sensitivity = np.concatenate(list(pool.map(linearize_chunk, chunks)))
    np.savez(args.out / "feedback.npz", gain=tracking_gains(sensitivity))
    print(f"Fitted {len(sensitivity)} feedback matrices", flush=True)


if __name__ == "__main__":
    main()
