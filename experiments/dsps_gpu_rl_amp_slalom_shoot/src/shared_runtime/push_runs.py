"""Paired, fixed-start DSP perturbation runs with the registered finish referee."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from sim import CAMERA_INTERVAL, DT, HISTORY, IMAGE_SIDE, BODY_DIM, ROOT, Pulse, Q1Runner, Sensors, compact_score, episode
from finish_referee import JOINT_FINISH_REFEREE

ROOT_RUN = ROOT / "runs/push-fixed-02"
REFERENCE = ROOT / "assets/full-course-147.npz"
V1 = ROOT / "runs/neural-residual/student.pt"
DEVELOPMENT = (
    (72, "pelvis", (.003, .001)), (110, "ball", (.0015, -.001)),
    (151, "pelvis", (.002, -.0015)), (172, "ball", (.002, -.002)),
    (245, "pelvis", (.0022, .0014)), (262, "ball", (.0017, -.0015)),
    (307, "pelvis", (.002, -.001)), (389, "ball", (-.0015, .001)),
    (430, "pelvis", (.003, .001)), (478, "ball", (.0012, -.0014)),
    (503, "ball", (.002, -.002)), (538, "pelvis", (-.001, -.002)),
)
HELDOUT = (
    (80, "pelvis", (.0026, -.0014)), (97, "ball", (.0018, .0012)),
    (144, "pelvis", (.0015, .0017)), (160, "ball", (.0022, -.001)),
    (215, "pelvis", (.0025, .0012)), (229, "ball", (.0016, -.0018)),
    (314, "pelvis", (.0018, -.0018)), (346, "ball", (.0015, .0015)),
    (420, "pelvis", (.001, -.0017)), (452, "ball", (.0014, -.0013)),
    (520, "pelvis", (.0013, .0014)), (546, "ball", (.0011, .0014)),
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    draft = path.with_name(f".{path.name}.partial")
    draft.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    draft.replace(path)


def register():
    def cases(rows):
        return [dict(case=f"{target}-{tick:03d}-{'neg' if sign < 0 else 'pos'}",
                     pulse=asdict(Pulse(tick, target, tuple(sign * x for x in delta))))
                for tick, target, delta in rows for sign in (-1, 1)]

    with np.load(REFERENCE, allow_pickle=False) as z:
        offset = z["offset"].tolist()
    protocol = dict(referee=JOINT_FINISH_REFEREE, referee_sha256=sha256(ROOT / "src/finish_referee.py"),
                    baseline_sha256=sha256(V1), reference_sha256=sha256(REFERENCE), offset_m=offset,
                    pulse_duration_s=DT, image_interval_steps=CAMERA_INTERVAL,
                    development=cases(DEVELOPMENT), heldout=cases(HELDOUT))
    ROOT_RUN.mkdir(exist_ok=True)
    path = ROOT_RUN / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(protocol)):
            raise ValueError("The registered DSP push protocol has changed")
    else:
        write_json(path, protocol)


def read_protocol():
    data = json.loads((ROOT_RUN / "protocol.json").read_text())
    if (data["referee_sha256"] != sha256(ROOT / "src/finish_referee.py") or
            data["reference_sha256"] != sha256(REFERENCE) or data["baseline_sha256"] != sha256(V1)):
        raise ValueError("The registered referee, baseline weights, or course reference has changed")
    return data


class BodySensors(Sensors):
    """Use the shared encoder and IMU interface without instantiating an RGB renderer."""

    def __init__(self):
        self.history = np.empty((HISTORY, BODY_DIM), dtype=np.float32)
        self.rgb = np.zeros((IMAGE_SIDE, IMAGE_SIDE, 3), dtype=np.uint8)

    def close(self):
        pass

    def camera(self, data):
        return self.rgb


def cases(data, bank):
    nominal = [("nominal", None)]
    if bank == "nominal":
        return nominal
    return nominal + [(row["case"], Pulse(**row["pulse"])) for row in data[bank]]


def paired_diagnostics(nominal, trace, pulse, score):
    start, n = pulse.tick, min(len(nominal["motor_actions"]), len(trace["motor_actions"]))
    before = slice(None, start + 1)
    exact = all(np.array_equal(nominal[k][before], trace[k][before]) for k in ("qpos", "qvel", "motor_actions"))
    q0, q1 = nominal["qpos"][:n + 1], trace["qpos"][:n + 1]
    u0, u1 = nominal["motor_actions"][:n], trace["motor_actions"][:n]
    root_error = np.linalg.norm(q1[:, :2] - q0[:, :2], axis=-1)
    ball_error = np.linalg.norm(q1[:, 29:31] - q0[:, 29:31], axis=-1)
    command_error = np.sqrt(np.mean((u1 - u0) ** 2, axis=-1))

    def first(values, threshold, step=DT, begin=None):
        indices = np.flatnonzero(values > threshold)
        indices = indices[indices >= (start if begin is None else begin)]
        return None if not len(indices) else round(float(indices[0] * step), 6)

    frames = min(len(nominal["physical"]), len(trace["physical"]))
    p0, p1 = nominal["physical"][:frames], trace["physical"][:frames]
    return dict(
        fixed_prefix_bit_exact=exact, onset_s=start * DT,
        changed_action_s=first(command_error, 1e-6),
        peak_action_rms_first_200ms=float(np.max(command_error[start:min(n, start + 11)], initial=0.)),
        root_drift_2cm_s=first(root_error, .02), ball_drift_2cm_s=first(ball_error, .02),
        different_floor_support_s=first(np.any(p0[:, 9:11] != p1[:, 9:11], axis=1), .5, .002, 10 * start),
        different_shoe_ball_contact_s=first(p0[:, 5] != p1[:, 5], .5, .002, 10 * start),
        prefinish_fall=score["first_fall_s"] is not None and score["first_fall_s"] <= score["scoring_stop_s"],
    )


def evaluate(args):
    protocol = read_protocol()
    digest = sha256(args.weights) if args.weights else None
    config = dict(bank=args.bank, policy=args.policy, weights_sha256=digest,
                  protocol_sha256=sha256(ROOT_RUN / "protocol.json"), referee=protocol["referee"])
    if args.mute_accel:
        config["mute_accel"] = True
    args.out.mkdir(parents=True, exist_ok=args.resume)
    header = args.out / "config.json"
    if header.exists():
        if json.loads(header.read_text()) != config:
            raise ValueError(f"Evaluation identity changed in {args.out}")
    elif any(args.out.iterdir()):
        raise ValueError(f"Existing result has no protocol: {args.out}")
    else:
        write_json(header, config)

    if args.policy == "candidate":
        from push_imu import ImuSensors, make_imu_runner
        runner = make_imu_runner(args.out / "plant")
        sensors = ImuSensors()
    else:
        runner = Q1Runner(args.out / "plant")
        camera = args.policy in ("v1-clock", "v1-sensor")
        sensors = Sensors(runner) if camera else BodySensors()
    if args.policy == "replay":
        with np.load(REFERENCE, allow_pickle=False) as z:
            motor = z["motor_actions"]

        def control(tick, observation):
            return motor[tick]
    elif args.policy == "candidate":
        from push_student import PushStudent
        model = PushStudent(args.weights, acceleration=not args.mute_accel)

        def control(tick, observation):
            return model.act(observation.body)
    else:
        from residual_student import ResidualStudent
        model = ResidualStudent(V1, body_only=args.policy == "v1-body",
                                observed_phase=args.policy == "v1-sensor")

        def control(tick, observation):
            return model.act(observation.seconds, observation.body, observation.rgb)

    offset = np.asarray(protocol["offset_m"])
    scores = []
    try:
        for name, pulse in cases(protocol, args.bank):
            if args.policy != "replay":
                model.reset()
            path = args.out / f"{name}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as archive:
                    trace = dict(archive)
            else:
                trace = episode(runner, offset, control, sensors=sensors, pulse=pulse, record=True)
                temp = args.out / f".{name}.partial.npz"
                np.savez_compressed(temp, **trace)
                temp.replace(path)
            if name == "nominal":
                nominal = trace
            score = compact_score(trace, referee_version=protocol["referee"])
            score.update(case=name, pulse=None if pulse is None else asdict(pulse), trace=path.name)
            if pulse is not None:
                score["diagnostics"] = paired_diagnostics(nominal, trace, pulse, score)
            scores.append(score)
            print(json.dumps(score), flush=True)
    finally:
        sensors.close()
    summary = dict(config, nominal_success=scores[0]["three_pole_success"],
                   push_successes=sum(row["three_pole_success"] for row in scores[1:]),
                   pushes=len(scores) - 1, episodes=scores)
    write_json(args.out / "results.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--bank", choices=("nominal", "development", "heldout"), default="development")
    parser.add_argument("--policy", choices=("replay", "v1-clock", "v1-sensor", "v1-body", "candidate"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mute-accel", action="store_true")
    args = parser.parse_args()
    if args.register:
        register()
    else:
        if args.out is None or args.policy is None:
            parser.error("--out and --policy are required")
        if args.policy == "candidate" and args.weights is None:
            parser.error("--weights is required for --policy candidate")
        if args.mute_accel and args.policy != "candidate":
            parser.error("--mute-accel requires --policy candidate")
        evaluate(args)
