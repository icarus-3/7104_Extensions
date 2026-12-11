"""Paired impulse boundaries for the frozen, fixed-start Q1 DSP student."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from sim import DT, Pulse, compact_score, course
from finish_referee import score_at_finish
from impulse_sweep import capture_trial, digest_trace
from push_imu import ImuSensors, make_imu_runner
from push_runs import REFERENCE, ROOT_RUN, read_protocol, sha256, write_json
from push_student import PushStudent

RUN = ROOT_RUN / "recovery-boundary-03"
WEIGHTS = ROOT_RUN / "push-student/student.npz"
NOMINAL_REFERENCE = ROOT_RUN / "impulse-ball-452-neg/0x-student-01.npz"
DOSES = (.5, 1., 2., 4.)
STAGE_TICKS = {"early": (120,), "mid": (280,), "late": (537,)}
HOLDOUT_TICKS = {"early": (94, 123), "mid": (254, 322), "late": (523, 557)}
SHIFT_TICKS = tuple(range(450, 455))
FINE_DOSES = tuple(np.arange(8, 17, dtype=float) / 4.)
OUTCOME = {(True, True): "both_pass", (True, False): "rescued",
           (False, True): "lost", (False, False): "both_fail"}


def read(path):
    return json.loads(path.read_text())


def case(stage, tick, target, sign, scale, vector):
    return dict(case_id=f"{stage}-{tick:03d}-{target}-{sign}-{scale:g}x", stage=stage, tick=tick,
                target=target, direction=sign, scale=scale, velocity_delta=np.asarray(vector).tolist())


def matrix(stages, targets, doses, vector):
    return [case(stage, tick, target, sign, scale, multiplier * scale * vector)
            for stage, ticks in stages.items() for tick in ticks for target in targets
            for sign, multiplier in (("A", 1.), ("B", -1.)) for scale in doses]


def contact_context(physical, tick):
    k = tick * 10
    return {label: physical[first:last, 9:11].mean(axis=0).round(2).tolist()
            for label, first, last in (("before_80ms", k - 40, k), ("during_20ms", k, k + 10),
                                       ("after_80ms", k + 10, k + 50))}


def register(out):
    original = read_protocol()
    source = next(item for item in original["heldout"] if item["case"] == "ball-452-neg")
    vector = np.asarray(source["pulse"]["velocity_delta"])
    heading = np.pi / 5.
    rotated = np.array([[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]]) @ vector
    locked = (ROOT_RUN / "heldout-lock.sha256").read_text().splitlines()[0].split()[0]
    if sha256(WEIGHTS) != locked:
        raise ValueError("The current student differs from the frozen model in the impulse experiment")
    with np.load(NOMINAL_REFERENCE, allow_pickle=False) as trace:
        judge = score_at_finish(trace, course.score_trace(trace)["original_referee"])
        physical = trace["physical"]
        marks = {"first_earlier_s": min(judge["poles"][0][who]["cross_s"] for who in ("robot", "ball")),
                 "first_later_s": max(judge["poles"][0][who]["cross_s"] for who in ("robot", "ball")),
                 "third_later_s": max(judge["poles"][2][who]["cross_s"] for who in ("robot", "ball")),
                 "joint_finish_s": judge["joint_finish_s"]}
    for stages in (STAGE_TICKS, HOLDOUT_TICKS):
        assert all(tick * DT < marks["first_earlier_s"] for tick in stages["early"])
        assert all(marks["first_later_s"] < tick * DT < marks["third_later_s"] for tick in stages["mid"])
        assert all(marks["third_later_s"] < tick * DT < marks["joint_finish_s"] for tick in stages["late"])
    all_ticks = {x for stages in (STAGE_TICKS, HOLDOUT_TICKS) for ticks in stages.values() for x in ticks}
    all_ticks.update(SHIFT_TICKS)
    design = dict(referee=original["referee"], referee_sha256=original["referee_sha256"],
                  student_sha256=locked, reference_sha256=sha256(REFERENCE),
                  nominal_reference_sha256=sha256(NOMINAL_REFERENCE), offset=original["offset_m"],
                  control_dt_s=DT, pulse_duration_s=original["pulse_duration_s"],
                  control_ticks_per_pulse=1, substeps_per_pulse=10,
                  reference_ball_velocity_delta_xy_m_s=vector.tolist(),
                  velocity_delta_at_1x_m_s=float(np.linalg.norm(vector)),
                  holdout_direction_rotation_deg=36., nominal_marks=marks, common_unpushed_control=True,
                  refinement_rule="Three interior points for a changing 0x–0.5x bracket; midpoint for each other changing bracket",
                  contact_context={str(k): contact_context(physical, k) for k in sorted(all_ticks)},
                  density=matrix({"legacy": SHIFT_TICKS}, ("ball",), FINE_DOSES, vector),
                  stage=matrix(STAGE_TICKS, ("ball", "pelvis"), DOSES, vector),
                  holdout=matrix(HOLDOUT_TICKS, ("ball", "pelvis"), DOSES, rotated))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "design.json"
    if path.exists():
        if read(path) != json.loads(json.dumps(design)):
            raise ValueError(f"Condition registration already differs in {out}")
    else:
        write_json(path, design)
    print({name: len(design[name]) for name in ("density", "stage", "holdout")}, flush=True)


def checked_design(out):
    design = read(out / "design.json")
    expected = {"referee_sha256": ROOT_RUN.parent.parent / "src/finish_referee.py",
                "student_sha256": WEIGHTS, "reference_sha256": REFERENCE,
                "nominal_reference_sha256": NOMINAL_REFERENCE}
    for key, path in expected.items():
        if sha256(path) != design[key]:
            raise ValueError(f"Frozen input changed: {path}")
    return design


LOCAL = {}


def worker_setup(out):
    config = read(out / "design.json")
    runner = make_imu_runner(out / "plants" / str(os.getpid()))
    with np.load(REFERENCE, allow_pickle=False) as z:
        motor = z["motor_actions"]
    with np.load(NOMINAL_REFERENCE, allow_pickle=False) as z:
        nominal = dict(z)
    env = runner.env
    ball = int(env.m.geom_bodyid[env.ball])
    pelvis = env.pelvis
    targets = {"ball": (ball, float(env.m.body_mass[ball])),
               "pelvis": (pelvis, float(env.m.body_subtreemass[pelvis]))}
    LOCAL.update(runner=runner, sensors=ImuSensors(), student=PushStudent(WEIGHTS),
                 motor=motor, nominal=nominal, targets=targets, config=config)


def verify_force(forces, pulse):
    if pulse is None:
        if forces:
            raise RuntimeError(f"Unexpected wrench in control: {forces}")
        return 0., [0., 0.], None
    body_id, mass = LOCAL["targets"][pulse.target]
    vector = mass * np.asarray(pulse.velocity_delta)
    expected = np.r_[vector / DT, np.zeros(4)]
    if (len(forces) != 1 or forces[0]["body_id"] != body_id or
            abs(forces[0]["time_s"] - pulse.tick * DT) > 1e-9 or
            not np.allclose(forces[0]["wrench"], expected, atol=1e-13, rtol=1e-13)):
        raise RuntimeError(f"Actual wrench differs from the registered pulse: {forces}")
    return float(np.linalg.norm(vector)), vector.tolist(), forces[0]


def rollout(job):
    folder, spec = job
    key = spec["case_id"]
    path = folder / f"{key}.json"
    if path.exists():
        previous = read(path)
        if previous["condition"] != spec:
            raise ValueError(f"Cached case has different settings: {path}")
        return previous
    cfg = LOCAL["config"]
    student = LOCAL["student"]
    tick = spec["tick"]
    pulse = None if tick is None else Pulse(tick, spec["target"], tuple(spec["velocity_delta"]))
    scores = {}
    before = digest_trace(LOCAL["nominal"], tick)
    for name in ("student", "fixed"):
        student.reset()

        def control(frame, obs):
            return student.act(obs.body) if name == "student" else LOCAL["motor"][frame]

        trace, forces = capture_trial(LOCAL["runner"], LOCAL["sensors"], np.asarray(cfg["offset"]), control, pulse)
        impulse, vector, force = verify_force(forces, pulse)
        if digest_trace(trace, tick) != before:
            raise RuntimeError(f"Perturbation and nominal states differ before onset: {key} / {name}")
        score = compact_score(trace, referee_version=cfg["referee"])
        trace_file = folder / f"{key}-{name}.npz"
        tmp = folder / f".{key}-{name}.partial.npz"
        np.savez_compressed(tmp, **trace)
        tmp.replace(trace_file)
        scores[name] = dict(score, trace=trace_file.name, force=force, trace_sha256=digest_trace(trace))
    pair = tuple(scores[name]["three_pole_success"] for name in ("student", "fixed"))
    result = dict(condition=spec, impulse_Ns=impulse, impulse_xy_Ns=vector, before_sha256=before,
                  paired_outcome=OUTCOME[pair], arms=scores)
    write_json(path, result)
    return result


def run_group(pool, out, name, conditions):
    folder = out / name
    folder.mkdir(exist_ok=True)
    rows = list(pool.map(rollout, ((folder, spec) for spec in conditions)))
    write_json(out / f"{name}-results.json", rows)
    print(name, len(rows), {value: sum(r["paired_outcome"] == value for r in rows) for value in OUTCOME.values()}, flush=True)
    return rows


def refinements(rows, baseline):
    start = tuple(baseline["arms"][n]["three_pole_success"] for n in ("student", "fixed"))
    groups = {}
    for row in rows:
        spec = row["condition"]
        ident = (spec["stage"], spec["tick"], spec["target"], spec["direction"])
        current = tuple(row["arms"][n]["three_pole_success"] for n in ("student", "fixed"))
        groups.setdefault(ident, []).append((spec["scale"], current, spec["velocity_delta"]))
    output = []
    for ident, group in groups.items():
        previous_scale, previous = 0., start
        for scale, outcome, vector in sorted(group):
            if previous != outcome:
                fractions = (.25, .50, .75) if previous_scale == 0 else (.5,)
                for fraction in fractions:
                    amount = previous_scale + (scale - previous_scale) * fraction
                    output.append(case(*ident, amount, np.asarray(vector) * (amount / scale)))
            previous_scale, previous = scale, outcome
    return output


def development(out, workers):
    design = checked_design(out)
    if not (out / "refinement-design.json").exists() and (out / "freeze.json").exists():
        raise ValueError("Development is already frozen")
    nominal = dict(case_id="no-push", stage="nominal", tick=None, target=None, direction=None,
                   scale=0., velocity_delta=[0., 0.])
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_setup, initargs=(out,)) as pool:
        baseline = run_group(pool, out, "nominal", [nominal])[0]
        if baseline["paired_outcome"] != "both_pass":
            raise RuntimeError("No-push control must pass for the boundary to be interpretable")
        run_group(pool, out, "density", design["density"])
        rows = run_group(pool, out, "stage", design["stage"])
        refine = refinements(rows, baseline)
        refine_path = out / "refinement-design.json"
        if refine_path.exists() and read(refine_path) != refine:
            raise ValueError("Development refinements disagree with the previous registration")
        write_json(refine_path, refine)
        run_group(pool, out, "refined", refine)


def freeze_manifest(out):
    design = checked_design(out)
    return dict(student_sha256=design["student_sha256"], referee_sha256=design["referee_sha256"],
                inputs={file: sha256(out / file) for file in ("design.json", "nominal-results.json",
                    "density-results.json", "stage-results.json", "refinement-design.json", "refined-results.json")})


def freeze(out):
    if (out / "holdout").exists():
        raise ValueError("The holdout already has recorded evaluations")
    manifest = freeze_manifest(out)
    write_json(out / "freeze.json", manifest)
    print("Development and pre-registered holdout conditions frozen", flush=True)


def holdout(out, workers):
    if read(out / "freeze.json") != freeze_manifest(out):
        raise ValueError("The locked development or holdout inputs changed")
    design = checked_design(out)
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_setup, initargs=(out,)) as pool:
        run_group(pool, out, "holdout", design["holdout"])


def window_verification(out, workers):
    if read(out / "freeze.json") != freeze_manifest(out):
        raise ValueError("The frozen main design changed")
    design = checked_design(out)
    original = np.asarray(design["reference_ball_velocity_delta_xy_m_s"])
    direction = np.pi / 5.
    rotation = np.array([[np.cos(direction), -np.sin(direction)],
                         [np.sin(direction), np.cos(direction)]])
    ticks = (448, 456)
    if set(ticks) & {row["tick"] for bank in ("density", "stage", "holdout") for row in design[bank]}:
        raise ValueError("A supplemental window onset overlaps the original design")
    conditions = matrix({"window": ticks}, ("ball", "pelvis"), DOSES, rotation @ original)
    with np.load(NOMINAL_REFERENCE, allow_pickle=False) as trace:
        nominal = {str(k): contact_context(trace["physical"], k) for k in ticks}
    window = dict(student_sha256=design["student_sha256"], referee_sha256=design["referee_sha256"],
                  main_freeze_sha256=sha256(out / "freeze.json"), conditions=conditions,
                  nominal_contact_context=nominal)
    path = out / "window-registration.json"
    if path.exists():
        if read(path) != window:
            raise ValueError("The supplemental window conditions changed")
    else:
        write_json(path, window)
    print("Supplemental verification protocol", sha256(path), flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_setup, initargs=(out,)) as pool:
        run_group(pool, out, "window", conditions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("register", "development", "freeze", "holdout", "window"))
    cli.add_argument("--out", type=Path, default=RUN)
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    if args.operation == "register":
        register(args.out)
    elif args.operation == "development":
        development(args.out, args.workers)
    elif args.operation == "freeze":
        freeze(args.out)
    elif args.operation == "holdout":
        holdout(args.out, args.workers)
    else:
        window_verification(args.out, args.workers)
