"""Evaluate DSP policies from a fresh course reset."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from sim import Pulse, Q1Runner, ROOT, Sensors, compact_score, episode
from finish_referee import JOINT_FINISH_REFEREE, LEGACY_REFEREE


def evaluation_cases(suite):
    nominal = ("nominal", (0., 0.), None)
    if suite == "nominal":
        return [nominal]
    if suite == "development":
        return [nominal, ("forward-small", (.00025, 0.), None),
                ("side-small", (0., -.00025), None),
                ("early-pelvis", (0., 0.), Pulse(72, "pelvis", (.003, .001))),
                ("late-ball", (0., 0.), Pulse(503, "ball", (.002, -.002))),
                ("late-pelvis", (0., 0.), Pulse(430, "pelvis", (-.003, -.001)))]
    if suite == "late-heldout":
        cases = []
        for tick, target, delta in ((443, "pelvis", (.0006, .0007)), (468, "ball", (.001, -.0007)),
                                    (493, "pelvis", (.0008, -.0011)), (505, "ball", (.0008, -.0012)),
                                    (533, "ball", (.0013, -.001)), (561, "pelvis", (.001, .0009))):
            for sign in (-1, 1):
                cases.append((f"{target}-{tick}-{sign}", (0., 0.),
                              Pulse(tick, target, tuple(sign * x for x in delta))))
        return [nominal, *cases]
    return [
        nominal,
        ("fwd-l", (-.0005, 0.), None),
        ("fwd-r", (.0005, 0.), None),
        ("side-l", (0., -.0005), None),
        ("side-r", (0., .0005), None),
        ("diag-a", (.0015, -.00075), None),
        ("diag-b", (-.0015, .00075), None),
        ("pelvis-early", (0., 0.), Pulse(110, "pelvis", (-.002, .001))),
        ("pelvis-mid", (0., 0.), Pulse(307, "pelvis", (.002, -.001))),
        ("pelvis-late", (0., 0.), Pulse(538, "pelvis", (-.001, -.002))),
        ("ball-early", (0., 0.), Pulse(110, "ball", (.0015, -.001))),
        ("ball-mid", (0., 0.), Pulse(389, "ball", (-.0015, .001))),
        ("ball-late", (0., 0.), Pulse(516, "ball", (.001, .0015))),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("bc", "local", "residual", "teacher", "predictive", "archive"),
                        required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", choices=("nominal", "development", "heldout", "late-heldout"),
                        default="heldout")
    parser.add_argument("--mask-camera-from", type=int)
    parser.add_argument("--gain-scale", type=float, default=1.)
    parser.add_argument("--body-only", action="store_true")
    parser.add_argument("--observed-phase", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--terminal", type=Path)
    parser.add_argument("--referee", choices=(JOINT_FINISH_REFEREE, LEGACY_REFEREE),
                        default=JOINT_FINISH_REFEREE)
    args = parser.parse_args()
    digest = None if args.weights is None else hashlib.sha256(args.weights.read_bytes()).hexdigest()
    config = dict(kind=args.kind, weights=str(args.weights), weights_sha256=digest,
                  suite=args.suite, masked_from_tick=args.mask_camera_from,
                  gain_scale=args.gain_scale, body_only=args.body_only,
                  observed_phase=args.observed_phase, referee_version=args.referee)
    terminal = None
    if args.terminal is not None:
        from terminal import terminal_action
        terminal = json.loads(args.terminal.read_text())["config"]
        config["terminal_sha256"] = hashlib.sha256(args.terminal.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=args.resume)
    config_path = args.out / "evaluation-config.json"
    if config_path.exists():
        saved_config = json.loads(config_path.read_text())
        saved_config.setdefault("referee_version", LEGACY_REFEREE)
        if saved_config != config:
            raise ValueError(f"Evaluation settings changed in {args.out}")
    elif any(args.out.iterdir()):
        raise ValueError(f"Existing experiment is missing an evaluation config: {args.out}")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    runner = Q1Runner(args.out / "plant")
    with np.load(ROOT / "assets/full-course-147.npz", allow_pickle=False) as baseline:
        offset, actions = baseline["offset"], baseline["motor_actions"]
    sensors = None
    student = None
    if args.kind in ("teacher", "predictive"):
        from teacher import FeedbackTeacher, PredictiveTeacher
        teacher_class = PredictiveTeacher if args.kind == "predictive" else FeedbackTeacher
        teacher = teacher_class(runner, args.weights)

        def controller(tick, obs):
            return actions[tick] + args.gain_scale * (teacher(tick, obs) - actions[tick])
    elif args.kind == "archive":
        def controller(tick, obs):
            return actions[tick]
    else:
        if args.kind == "bc":
            from student import load_student
            student = load_student(args.weights)
        else:
            if args.kind == "local":
                from local_student import LocalStudent as Model
            else:
                from residual_student import ResidualStudent as Model
            student = Model(args.weights, gain=args.gain_scale, body_only=args.body_only,
                            observed_phase=args.observed_phase)
        sensors = Sensors(runner)

        def controller(tick, obs):
            action = student.act(obs.seconds, obs.body, obs.rgb)
            return action if terminal is None else terminal_action(action, obs.body, tick, terminal)

    record = dict(config, episodes=[])
    try:
        for name, delta, pulse in evaluation_cases(args.suite):
            if args.kind in ("local", "residual"):
                student.reset()
            file = f"{name}.npz"
            trace_path = args.out / file
            if trace_path.exists():
                with np.load(trace_path, allow_pickle=False) as trace:
                    result = compact_score(trace, referee_version=args.referee)
            else:
                trace = episode(runner, offset + delta, controller, sensors=sensors, pulse=pulse,
                                blocked_from=args.mask_camera_from)
                result = compact_score(trace, referee_version=args.referee)
                temp = args.out / f".{file}.partial.npz"
                np.savez_compressed(temp, **trace)
                temp.replace(trace_path)
            result.update(case=name, start_offset_delta_m=delta, trace=file,
                          pulse=None if pulse is None else asdict(pulse))
            record["episodes"].append(result)
            print(json.dumps(result), flush=True)
    finally:
        if sensors is not None:
            sensors.close()
    record["successes"] = sum(row["three_pole_success"] for row in record["episodes"])
    record["legacy_successes"] = sum(row["legacy_three_pole_success"] for row in record["episodes"])
    record["quality_successes"] = sum(row["three_pole_success"] and row["window_quality_pass"]
                                      for row in record["episodes"])
    temp = args.out / ".results.partial.json"
    temp.write_text(json.dumps(record, indent=2) + "\n")
    temp.replace(args.out / "results.json")


if __name__ == "__main__":
    main()
