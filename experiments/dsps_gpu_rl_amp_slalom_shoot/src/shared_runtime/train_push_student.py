"""Train bounded student feedback weights on full-physics development pushes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from push_imu import ImuSensors, make_imu_runner
from push_runs import REFERENCE, ROOT_RUN, V1, cases, read_protocol, write_json
from push_student import PushStudent
from sim import ROOT, compact_score, episode


def pretrained_jacobian():
    import torch
    from residual_student import ResidualStudent

    torch.set_num_threads(1)
    model = ResidualStudent(V1).model
    with torch.inference_mode():
        phase = torch.arange(725)[:, None] * model.frequencies
        phase = torch.cat((phase.sin(), phase.cos()), dim=-1)
        first, second, third = (model.joint_net[i] for i in (0, 2, 4))
        h1 = torch.tanh(phase @ first.weight[:, :64].T + first.bias)
        h2 = torch.tanh(second(h1))
        propagated = (third.weight[None] * (1. - h2.square())[:, None]) @ second.weight
        return ((propagated * (1. - h1.square())[:, None]) @ first.weight[:, 64:164]).numpy()


def prepare(directory):
    directory.mkdir(parents=True)
    protocol = read_protocol()
    runner = make_imu_runner(directory / "plant")
    sensors = ImuSensors()
    with np.load(REFERENCE, allow_pickle=False) as archive:
        source = dict(archive)
    motor = source["motor_actions"]
    trace = episode(runner, protocol["offset_m"], lambda k, _: motor[k], sensors=sensors, record=True,
                    stop_on_fall=False)
    identical = {k: bool(np.array_equal(trace[k], source[k])) for k in ("qpos", "qvel", "physical", "motor_actions")}
    if not all(identical.values()):
        raise RuntimeError(f"Onboard instrumentation changed the reference rollout: {identical}")
    assert compact_score(trace)["three_pole_success"]
    np.savez_compressed(directory / "nominal.npz", **{k: v for k, v in trace.items() if k != "rgb"})
    with np.load(ROOT / "runs/central-teacher/feedback.npz", allow_pickle=False) as lqr:
        full = lqr["gain"]
    body_lqr = np.zeros((len(full), 22, 50), dtype=np.float32)
    body_lqr[:, :, :22] = -full[:, :, 6:28]
    body_lqr[:, :, 22:44] = -full[:, :, 40:62]
    body_lqr[:, :, 44] = -full[:, :, 4]
    body_lqr[:, :, 45] = full[:, :, 3]
    body_lqr[:, :, 47:50] = -full[:, :, 37:40]
    np.savez(directory / "prototype.npz", motor=motor, body_ref=trace["body"],
             neural_jacobian=pretrained_jacobian(), balance_jacobian=body_lqr)
    write_json(directory / "instrumentation-check.json", dict(identical=identical, channel="policy_base accelerometer"))
    print("Instrumentation preserves the 725-step rollout exactly", flush=True)


WORKER = {}


def initialize(directory):
    protocol = read_protocol()
    runner = make_imu_runner(directory / f"worker-{os.getpid()}")
    with np.load(directory / "prototype.npz", allow_pickle=False) as z:
        model = dict(z)
    with np.load(directory / "nominal.npz", allow_pickle=False) as z:
        nominal = dict(z)
    sensors = ImuSensors()
    offset = np.asarray(protocol["offset_m"])
    runner.reset(offset)
    dev = cases(protocol, "development")[1:]
    onsets = {p.tick for _, p in dev}
    snapshots = {}
    for k in range(max(onsets) + 1):
        if k in onsets:
            prefix = {key: nominal[key][:k + 1] for key in ("qpos", "qvel")}
            prefix["motor_actions"] = nominal["motor_actions"][:k]
            for key in ("physical", "shoe_force", "floor_vertical"):
                prefix[key] = nominal[key][:10 * k]
            snapshots[k] = (runner.snapshot(), sensors.history.copy(), sensors.accel_history.copy(), prefix)
        sensors.observe(runner, k)
        runner.step(model["motor"][k])
    WORKER.update(runner=runner, model=model, offset=offset, snapshots=snapshots, dev=dev, sensors=sensors)


def rollout_trial(job):
    idx, gains = job
    runner, sensors = WORKER["runner"], WORKER["sensors"]
    student = PushStudent(dict(WORKER["model"], gains=np.asarray(gains)))

    def controller(tick, obs):
        return student.act(obs.body)

    results = []
    for case, pulse in WORKER["dev"]:
        data, hist, accel_hist, prefix = WORKER["snapshots"][pulse.tick]
        runner.restore(data)
        sensors.history[:] = hist
        sensors.accel_history[:] = accel_hist
        student.reset()
        student.phase = pulse.tick
        trace = episode(runner, WORKER["offset"], controller, sensors=sensors, pulse=pulse, prefix=prefix)
        result = compact_score(trace)
        progress = float(np.max(np.minimum(trace["physical"][:, 1], trace["physical"][:, 13])))
        result.update(case=case, progress_m=progress)
        results.append(result)
    passes = sum(x["three_pole_success"] for x in results)
    secondary = sum(.7 * x["three_poles_passed"] + .16 * x["paired_crossings"] + .12 * x["progress_m"]
                    - .12 * min(x["task_max_gap_m"], 2.) for x in results)
    return dict(id=idx, gains=list(gains), passes=passes, secondary=secondary, results=results)


def train(directory, workers, population, generations):
    if (directory / "student.npz").exists():
        raise FileExistsError(directory / "student.npz")
    center = np.array([.15, .06, .5, .03, .35, .35, .4, .4])
    spread = np.array([.22, .15, .8, .047, .9, .9, .95, .95])
    lower = np.array([-.25, -.12, -.5, -.035, -1.4, -1.4, -2., -2.])
    upper = np.array([.85, .5, 2.7, .16, 2.7, 2.7, 2.8, 2.8])
    rng = np.random.default_rng(2026120902)
    previous = directory / "population.json"
    history = []
    anchors = [np.zeros(8), center, [0, 0, .4, .03, .6, .6, 0, 0],
               [.08, 0, 0, 0, 0, 0, 0, 0], [0, .08, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 1., 1.], [0, 0, .7, .05, .4, .4, 1.2, 1.2],
               [.12, .05, .8, .015, 0, 0, -.5, 1.2]]

    def rank(item):
        return item["passes"], item["secondary"], -np.linalg.norm(item["gains"])

    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(directory,)) as pool:
        for generation in range(generations):
            drawn = rng.normal(center, spread, size=(population - len(anchors), len(center))).clip(lower, upper)
            candidates = list(np.asarray(anchors)) + list(drawn)
            jobs = list(enumerate((a.tolist() for a in candidates), start=len(history)))
            for result in pool.map(rollout_trial, jobs):
                history.append(result)
                print(generation, result["id"], result["passes"], round(result["secondary"], 2), flush=True)
            elite = sorted(history, key=rank, reverse=True)[:max(4, population // 4)]
            elite_weights = np.asarray([x["gains"] for x in elite])
            center = elite_weights.mean(axis=0)
            spread = .40 * spread + .60 * np.maximum(elite_weights.std(axis=0), .06 * (upper - lower))
            anchors = [elite_weights[0] * .5, elite_weights[0] * 1.2]
            write_json(previous, history)
    winner = max(history, key=rank)
    with np.load(directory / "prototype.npz", allow_pickle=False) as z:
        np.savez_compressed(directory / "student.npz", **dict(z), gains=np.asarray(winner["gains"]))
    write_json(directory / "selected.json", dict(winner, development_trials=len(winner["results"]),
                                                   population=population, generations=generations, candidates=len(history)))
    print("selected", winner["id"], winner["passes"], winner["gains"], flush=True)


def train_phase(directory, workers):
    if (directory / "phase-refinement.json").exists():
        raise FileExistsError(directory / "phase-refinement.json")
    history = json.loads((directory / "population.json").read_text())
    with np.load(directory / "student.npz", allow_pickle=False) as checkpoint:
        base = checkpoint["gains"]
    early = max(history, key=lambda x: sum(r["paired_crossings"] for r in x["results"]
                                          if int(r["case"].split("-")[1]) < 350))
    anchors = [base, .45 * base, np.asarray(early["gains"]), np.zeros_like(base)]
    candidate = [np.r_[base, 0.].tolist()]
    candidate.extend(np.r_[anchor, slope].tolist() for anchor in anchors
                     for slope in (-.75, -.35, .20, .50, .90, 1.45))
    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(directory,)) as pool:
        for row in pool.map(rollout_trial, enumerate(candidate)):
            row["early_passes"] = sum(r["three_pole_success"] for r in row["results"]
                                      if int(r["case"].split("-")[1]) < 350)
            results.append(row)
            print(row["id"], row["passes"], row["early_passes"], round(row["secondary"], 3), flush=True)
    write_json(directory / "phase-refinement.json", results)
    baseline = results[0]
    eligible = [r for r in results[1:] if r["passes"] >= baseline["passes"] and r["early_passes"] > 0]
    if eligible:
        chosen = max(eligible, key=lambda r: (r["passes"], r["early_passes"], r["secondary"]))
        with np.load(directory / "prototype.npz", allow_pickle=False) as z:
            np.savez_compressed(directory / "phase-student.npz", **dict(z), gains=np.asarray(chosen["gains"]))
        write_json(directory / "phase-selected.json", chosen)
        print("phase selected", chosen["id"], flush=True)
    else:
        print("No fractional-phase arm recovered an early case while preserving the overall pass count", flush=True)


def train_inertial(source, directory, workers):
    import shutil
    import mujoco

    directory.mkdir(parents=True)
    with np.load(source / "student.npz", allow_pickle=False) as model:
        base = model["gains"]
    with np.load(source / "prototype.npz", allow_pickle=False) as proto:
        reference = dict(proto)
    shutil.copyfile(source / "nominal.npz", directory / "nominal.npz")
    with np.load(REFERENCE, allow_pickle=False) as record:
        count = len(reference["motor"])
        rotations = np.empty((count, 9))
        for dst, quat in zip(rotations, record["qpos"][:count, 3:7], strict=True):
            mujoco.mju_quat2Mat(dst, quat)
    with np.load(ROOT / "runs/central-teacher/feedback.npz", allow_pickle=False) as teacher:
        root_jacobian = -teacher["gain"][:, :, [0, 1, 2, 34, 35, 36, 5]].astype(np.float32)
    reference.update(reference_rotation=rotations.reshape(-1, 3, 3), root_jacobian=root_jacobian)
    np.savez(directory / "prototype.npz", **reference)

    rng = np.random.default_rng(2026120903)
    inertial = [(0., 0., 0.), (0., .10, 0.), (0., .25, 0.), (.10, .12, 0.),
                (.25, .18, .12), (.40, .28, .12), (-.14, -.10, 0.), (-.28, -.22, -.10)]
    inertial += [tuple(p) for p in rng.normal([.23, .18, .12], [.25, .22, .16], (16, 3))]
    candidate = [np.r_[base, 0., *i].tolist() for i in inertial]
    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(directory,)) as pool:
        for row in pool.map(rollout_trial, enumerate(candidate)):
            early = [r for r in row["results"] if int(r["case"].split("-")[1]) < 350]
            row["early_passes"] = sum(r["three_pole_success"] for r in early)
            row["early_certified_poles"] = sum(r["three_poles_passed"] for r in early)
            results.append(row)
            print(row["id"], row["passes"], row["early_passes"], row["early_certified_poles"], flush=True)
    write_json(directory / "inertial-refinement.json", results)
    eligible = [r for r in results[1:] if r["passes"] >= results[0]["passes"] and r["early_passes"] > 0]
    if eligible:
        winner = max(eligible, key=lambda r: (r["passes"], r["early_passes"], r["secondary"]))
        np.savez_compressed(directory / "student.npz", **reference, gains=np.asarray(winner["gains"]))
        write_json(directory / "selected.json", winner)
    else:
        print("No inertial-arm candidate recovered an early case while preserving the pass count", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--phase-refinement", action="store_true")
    parser.add_argument("--inertial-refinement", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT_RUN / "push-student")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--generations", type=int, default=3)
    options = parser.parse_args()
    if options.prepare:
        prepare(options.out)
    elif options.phase_refinement:
        train_phase(options.out, options.workers)
    elif options.inertial_refinement is not None:
        train_inertial(options.inertial_refinement, options.out, options.workers)
    else:
        train(options.out, options.workers, options.population, options.generations)
