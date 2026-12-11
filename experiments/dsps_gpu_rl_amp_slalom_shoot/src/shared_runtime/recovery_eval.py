"""Complete development rolls and post-freeze paired acceptance."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from recovery_io import EXP, LOCAL, protocol, pulse, read, save_npz, setup, sha256, write_json
from recovery_student import RecoveryStudent
from impulse_sweep import capture_trial, digest_trace
from recovery_teacher import WINDOW, stable_contact
from sim import compact_score


CACHE = {}


def prepare_workers(folder):
    setup(folder)
    torch.set_num_threads(1)


def diagnostics(trace, spec):
    if spec is None:
        return None
    p = trace["physical"]
    first = min((spec["tick"] + 1) * 10, len(p) - 1)
    stop = min(len(p), first + WINDOW * 10)
    window = p[first:stop]
    d = stable_contact(p, first, stop)
    nominal = stable_contact(LOCAL["nominal"]["physical"], first, first + WINDOW * 10)
    progress = float(min(window[-1, 13], window[-1, 1]) - min(window[0, 13], window[0, 1]))
    gap = float(np.max(np.linalg.norm(window[:, 13:15] - window[:, 1:3], axis=1)))
    return dict(next_stable_touchdown_s=None if d is None else float(p[d[0], 0]),
                stable_foot=None if d is None else ["left", "right"][d[1]],
                next_support_switch=bool(d is not None and nominal is not None and d[1] == nominal[1]),
                possession_through_window=gap <= .45000001, progress_over_window_m=progress,
                continued_towards_next_pole=progress >= .075, fall_over_window=bool(window[:, 8].any()))


def evaluate_arm(spec, choice, arm, trace_path=None):
    runner, sensors, old = (LOCAL[key] for key in ("runner", "sensors", "old"))
    if arm == "residual":
        key = (choice["checkpoint"], choice["gain"])
        if key not in CACHE:
            CACHE[key] = RecoveryStudent(EXP / key[0], gain=key[1], old=old)
        model = CACHE[key]
        model.reset()

        def control(k, obs):
            return model.act(obs.body)
    elif arm == "old":
        old.reset()

        def control(k, obs):
            return old.act(obs.body)
    elif arm == "fixed":
        motor = LOCAL["nominal"]["motor_actions"]

        def control(k, obs):
            return motor[k]
    else:
        raise ValueError(arm)
    disturbance = pulse(spec)
    trace, force = capture_trial(runner, sensors, LOCAL["offset"], control, disturbance)
    if disturbance is None:
        assert not force
    else:
        env = runner.env
        body = env.pelvis if disturbance.target == "pelvis" else int(env.m.geom_bodyid[env.ball])
        mass = env.m.body_subtreemass[body] if disturbance.target == "pelvis" else env.m.body_mass[body]
        wrench = np.r_[mass * np.asarray(disturbance.velocity_delta) / .02, np.zeros(4)]
        if (len(force) != 1 or force[0]["body_id"] != body or
                abs(force[0]["time_s"] - .02 * disturbance.tick) > 1e-9 or
                not np.allclose(force[0]["wrench"], wrench, rtol=1e-13, atol=1e-13)):
            raise RuntimeError(f"The actual force differed from the registered pulse: {spec['case']}")
        if digest_trace(trace, disturbance.tick) != digest_trace(LOCAL["nominal"], disturbance.tick):
            raise RuntimeError(f"Paired physical prefix changed: {spec['case']}/{arm}")
    score = dict(compact_score(trace), phase_diagnostic=diagnostics(trace, spec), applied_wrench=force,
                 physical_digest=digest_trace(trace))
    if trace_path is not None:
        save_npz(trace_path, **trace)
        score["trace"] = str(trace_path.relative_to(EXP))
    return score


def development_roll(job):
    choice, spec = job
    result = evaluate_arm(spec, choice, "residual")
    return dict(case=spec["case"] if spec else "nominal", spec=spec, grade=result)


def select(fit, output, previous, workers):
    from itertools import product

    cfg = protocol()
    if (EXP / "freeze.json").exists():
        raise RuntimeError("Checkpoint selection ends at the holdout freeze")
    choices = [{"checkpoint": p, "gain": g} for p, g in product(read(fit / "fit.json")["checkpoints"], (.5, 1.))]
    if previous is not None:
        choice = read(previous)["selected"]["choice"]
        if choice not in choices:
            choices.append(choice)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "selection.json").exists():
        raise FileExistsError(output / "selection.json")
    settings = output / "candidates.json"
    if settings.exists() and read(settings) != choices:
        raise RuntimeError("Selection retry changed its registered checkpoint choices")
    write_json(settings, choices)
    metrics = output / "metrics.json"
    results = read(metrics) if metrics.exists() else []
    if [item["choice"] for item in results] != choices[:len(results)]:
        raise RuntimeError("Previous candidate evaluations do not match the current selection")
    with ProcessPoolExecutor(max_workers=workers, initializer=prepare_workers, initargs=(output.relative_to(EXP),)) as pool:
        for choice in choices[len(results):]:
            rows = list(pool.map(development_roll, ((choice, spec) for spec in [None, *cfg["development"]])))
            stages = {}
            for stage in ("early", "mid"):
                cases = [r for r in rows[1:] if r["spec"]["stage"] == stage]
                stages[stage] = dict(passed=sum(r["grade"]["three_pole_success"] for r in cases), cases=len(cases))
            result = dict(choice=choice, nominal_passed=rows[0]["grade"]["three_pole_success"],
                          stages=stages, dev_passes=sum(r["grade"]["three_pole_success"] for r in rows[1:]),
                          development_poles=sum(r["grade"]["three_poles_passed"] for r in rows[1:]),
                          local_possession=sum(r["grade"]["phase_diagnostic"]["possession_through_window"] for r in rows[1:]),
                          local_switches=sum(r["grade"]["phase_diagnostic"]["next_support_switch"] for r in rows[1:]),
                          progress=sum(r["grade"]["phase_diagnostic"]["progress_over_window_m"] for r in rows[1:]), rows=rows)
            results.append(result)
            print(choice, result["dev_passes"], result["development_poles"], result["local_switches"], flush=True)
            write_json(output / "metrics.json", results)
    selected = max(results, key=lambda r: (r["nominal_passed"], r["dev_passes"], r["development_poles"],
                                           r["local_possession"], r["local_switches"], r["progress"]))
    if not selected["nominal_passed"]:
        raise RuntimeError("No student retained the nominal control")
    write_json(output / "selection.json", dict(selected=selected, candidates=len(results),
                                                  registration_sha256=sha256(EXP / "registration.json")))


def freeze(selection):
    cfg = protocol()
    if (EXP / "acceptance").exists():
        raise RuntimeError("Acceptance already exists")
    record = read(selection)
    current = sha256(EXP / "registration.json")
    if record["registration_sha256"] != current:
        raise ValueError("Selection was made with a different development registration")
    choice = record["selected"]["choice"]
    checkpoint = EXP / choice["checkpoint"]
    write_json(EXP / "freeze.json", dict(choice=choice, checkpoint_sha256=sha256(checkpoint),
        registration_sha256=current, referee_sha256=cfg["inputs"]["judge"],
        selection_file=str(selection.relative_to(EXP)), selection_sha256=sha256(selection)))


def paired_run(job):
    name, spec, choice = job
    label = spec["case"] if spec else "nominal"
    out = EXP / "acceptance" / name
    score_path = out / f"{label}.json"
    if score_path.exists():
        return read(score_path)
    scores = {arm: evaluate_arm(spec, choice, arm, out / f"{label}-{arm}.npz")
              for arm in ("fixed", "old", "residual")}
    result = dict(case=label, condition=spec, arms=scores)
    write_json(score_path, result)
    print(name, label, [scores[arm]["three_pole_success"] for arm in ("fixed", "old", "residual")], flush=True)
    return result


def accept(workers):
    cfg = protocol()
    frozen = read(EXP / "freeze.json")
    choice = frozen["choice"]
    if (sha256(EXP / choice["checkpoint"]) != frozen["checkpoint_sha256"] or
            sha256(EXP / "registration.json") != frozen["registration_sha256"] or
            sha256(EXP / frozen["selection_file"]) != frozen["selection_sha256"]):
        raise RuntimeError("The frozen policy or design has changed")
    for name in ("holdout", "regression"):
        (EXP / "acceptance" / name).mkdir(parents=True, exist_ok=True)
    jobs = [("holdout", r, choice) for r in cfg["holdout"]] + [("regression", r, choice) for r in [None, *cfg["late"]]]
    with ProcessPoolExecutor(max_workers=workers, initializer=prepare_workers, initargs=("acceptance",)) as pool:
        results = list(pool.map(paired_run, jobs))
    write_json(EXP / "acceptance" / "results.json", dict(freeze=frozen, holdout=results[:len(cfg["holdout"])],
                                                       regression=results[len(cfg["holdout"]):]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("select", "freeze", "accept"))
    cli.add_argument("--fit", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--selection", type=Path)
    cli.add_argument("--workers", type=int, default=8)
    options = cli.parse_args()
    if options.operation == "select":
        select(options.fit.resolve(), options.out.resolve(), options.previous, options.workers)
    elif options.operation == "freeze":
        freeze(options.selection.resolve())
    else:
        accept(options.workers)
