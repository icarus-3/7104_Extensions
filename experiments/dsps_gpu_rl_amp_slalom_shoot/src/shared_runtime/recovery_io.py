"""Registered early-recovery conditions and reproducible Q1 plant snapshots."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import os
from pathlib import Path
import re
import sys

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[4]
REG_PATH = REPO / "experiments/dsps_multistep_tvlqr_dagger/results/registration_holdout_320.json"

from sim import DT, Pulse, compact_score, episode
from push_imu import make_imu_runner
DEVELOPMENT_TICKS = {"early": (118, 120, 123, 125), "mid": (276, 278, 280, 282)}
HOLDOUT_ORDER = {"early": (106, 109, 112, 117, 121, 124, 128, 131, 107, 113, 119, 127, 130),
                 "mid": (266, 269, 273, 275, 279, 281, 285, 289, 267, 271, 274, 283, 287)}
DEV_LEVELS = (.0625, .125, .25, .5)
TEST_LEVELS = (.125, .25, .5)
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def read(path):
    return json.loads(path.read_text())


def condition(phase, tick, scale, sign, direction, target="pelvis"):
    return dict(case=f"{phase}-{tick:03d}-{target}-{sign}-{scale:g}x", stage=phase, tick=tick,
                scale=scale, sign=sign, target=target, velocity_delta=(scale * direction).tolist())


def matrix(stages, scales, direction):
    return [condition(phase, k, scale, sign, multiplier * direction)
            for scale in scales for phase, ticks in stages.items() for k in ticks
            for sign, multiplier in (("A", 1.), ("B", -1.))]


def old_onsets(source):
    prior_boundary = ROOT_RUN / "recovery-boundary-03"
    compiled = read(prior_boundary / "design.json")
    used = {c["pulse"]["tick"] for key in ("development", "heldout") for c in source[key]}
    used.update(c["tick"] for key in ("density", "stage", "holdout") for c in compiled[key])
    used.update(c["tick"] for c in read(prior_boundary / "window-registration.json")["conditions"])
    for name in ("feedback-camera-data", "central-predictive-camera"):
        used.update(c["pulse"]["tick"] for c in read(LAB / "runs" / name / "index.json") if c["pulse"])
    for path in (LAB / "src/evaluate.py", LAB / "src/teacher.py"):
        used.update(int(x) for x in re.findall(r'(?:Pulse\(\s*|\(\s*)(\d+)\s*,\s*"(?:ball|pelvis)"', path.read_text()))
    return used


def support_context(physical, k):
    i = k * 10
    return {key: physical[a:b, 9:11].mean(axis=0).round(2).tolist()
            for key, a, b in (("prior_60ms", i - 30, i), ("pulse_20ms", i, i + 10),
                              ("next_60ms", i + 10, i + 40))}


def register():
    original = read_protocol()
    previous = next(c for c in original["heldout"] if c["case"] == "ball-452-neg")
    direction = np.asarray(previous["pulse"]["velocity_delta"])
    # This rotation belongs to both banks, so held-out timing is the only novel factor shared across banks.
    angle = np.deg2rad(18.)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    direction = rotation @ direction
    used = old_onsets(original)
    dev_ticks = {k for ticks in DEVELOPMENT_TICKS.values() for k in ticks}
    held = {phase: [k for k in ordered if k not in used | dev_ticks][:8]
            for phase, ordered in HOLDOUT_ORDER.items()}
    assert all(len(ticks) == 8 for ticks in held.values()), held
    with np.load(NOMINAL, allow_pickle=False) as archive:
        physical = archive["physical"]
    contexts = {str(k): support_context(physical, k) for k in sorted(dev_ticks | {k for seq in held.values() for k in seq})}
    late = [condition("late", 452, s, "A", np.asarray(previous["pulse"]["velocity_delta"]), "ball")
            for s in (.5, 1., 2., 4.)]
    late += [condition("late", 537, 4., sign, multiplier * np.asarray(previous["pulse"]["velocity_delta"]))
             for sign, multiplier in (("A", 1.), ("B", -1.))]
    inputs = {"judge": sha256(LAB / "src/finish_referee.py"), "old_student": sha256(WEIGHTS),
              "nominal": sha256(NOMINAL), "reference": sha256(REFERENCE), "central_gains": sha256(GAINS)}
    config = dict(referee=original["referee"], pulse_duration_s=DT, offset_forward_left_m=original["offset_m"],
                  direction_reference_xy_m_s=direction.tolist(), nominal_contact_context=contexts,
                  prior_onset_exclusion=sorted(used), dev_ticks=DEVELOPMENT_TICKS, holdout_ticks=held,
                  inputs=inputs, development=matrix(DEVELOPMENT_TICKS, DEV_LEVELS, direction),
                  holdout=matrix(held, TEST_LEVELS, direction), late=late,
                  compared_policies=["fixed_motor_replay", "old_imu_student", "residual_student"],
                  holdout_analysis="paired bootstrap by onset tick within each stage")
    path = EXP / "registration.json"
    if path.exists():
        if read(path) != json.loads(json.dumps(config)):
            raise ValueError("The registered recovery design has changed")
    else:
        write_json(path, config)
    print("dev",len(config["development"]),"heldout",len(config["holdout"]),"ticks",held,flush=True)
    print("registration sha256", sha256(path), flush=True)


def protocol():
    """Return the frozen 320-case paired registration manifest."""
    return read(REG_PATH)


def pulse(spec):
    return None if spec is None else Pulse(spec["tick"], spec["target"], tuple(spec["velocity_delta"]))


def step_with_push(runner, command, disturbance, tick):
    env = runner.env
    if disturbance is None or tick != disturbance.tick:
        return runner.step(command)
    body = env.pelvis if disturbance.target == "pelvis" else int(env.m.geom_bodyid[env.ball])
    mass = env.m.body_subtreemass[body] if disturbance.target == "pelvis" else env.m.body_mass[body]
    env.d.xfrc_applied[body, :2] = mass * np.asarray(disturbance.velocity_delta) / DT
    try:
        return runner.step(command)
    finally:
        env.d.xfrc_applied[body, :2] = 0.


def snapshot(runner, sensors, old):
    env = runner.env
    state = np.empty(mujoco.mj_stateSize(env.m, STATE))
    mujoco.mj_getState(env.m, env.d, state, STATE)
    return dict(data=runner.snapshot(), state=state, sensor_data=env.d.sensordata.copy(),
                history=sensors.history.copy(), accel_history=sensors.accel_history.copy(),
                phase=old.phase, accel_impulse=old.accel_impulse.copy())


def load_snapshot(runner, sensors, old, saved):
    runner.restore(saved["data"])
    sensors.history[:] = saved["history"]
    sensors.accel_history[:] = saved["accel_history"]
    old.reset()
    old.phase = saved["phase"]
    old.accel_impulse[:] = saved["accel_impulse"]


def save_npz(path, **items):
    temp = path.with_name(f".{path.name}.partial.npz")
    np.savez_compressed(temp, **items)
    temp.replace(path)


LOCAL = {}


def setup(pool_folder):
    cfg = protocol()
    runner = make_imu_runner(EXP / pool_folder / "plant" / str(os.getpid()))
    with np.load(NOMINAL, allow_pickle=False) as z:
        reference = dict(z)
    LOCAL.update(cfg=cfg, runner=runner, sensors=ImuSensors(), old=PushStudent(WEIGHTS),
                 nominal=reference, offset=np.asarray(cfg["offset_forward_left_m"]))


def baseline(spec):
    folder = EXP / "baseline" / spec["case"]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "score.json").exists():
        return read(folder / "score.json")
    runner, sensors, old = (LOCAL[k] for k in ("runner", "sensors", "old"))
    disturbance = pulse(spec)
    old.reset()
    trace = episode(runner, LOCAL["offset"], lambda k, obs: old.act(obs.body), sensors=sensors,
                    pulse=disturbance, record=True)
    nominal = LOCAL["nominal"]
    if digest_trace(trace, disturbance.tick) != digest_trace(nominal, disturbance.tick):
        raise RuntimeError(f"The physical prefix before {spec['case']} differs from nominal")
    physics = trace["physical"]
    n_substeps = min(len(physics), len(nominal["physical"]))
    change = np.flatnonzero(np.any(physics[:n_substeps, 9:11] != nominal["physical"][:n_substeps, 9:11], axis=1))
    changed = change[change >= 10 * disturbance.tick]
    first = disturbance.tick + 1
    ticks = {"first_control_after_push": first}
    if len(changed):
        ticks["near_first_support_change"] = max(first, int(changed[0] // 10))
    ticks = {key: t for key, t in ticks.items() if t < len(trace["motor_actions"])}
    runner.reset(LOCAL["offset"])
    old.reset()
    stored = {}
    if ticks:
        for k in range(max(ticks.values()) + 1):
            if k in ticks.values():
                if not np.array_equal(runner.env.d.qpos, trace["qpos"][k]):
                    raise RuntimeError("Old policy did not reproduce the recorded snapshot state")
                saved = snapshot(runner, sensors, old)
                content = {name: arr for name, arr in saved.items() if name != "data"}
                save_npz(folder / f"snapshot-{k:03d}.npz", **content)
                stored[k] = str((folder / f"snapshot-{k:03d}.npz").relative_to(EXP))
            obs = sensors.observe(runner, k)
            output = old.act(obs.body)
            if not np.array_equal(output, trace["motor_actions"][k]):
                raise RuntimeError("Old student snapshot prefix changed")
            step_with_push(runner, output, disturbance, k)
    save_npz(folder / "trace.npz", **{k: value for k, value in trace.items() if k != "rgb"})
    result = dict(compact_score(trace), **spec, snapshot_ticks=ticks, snapshots=stored,
                  first_support_deviation_s=None if not len(changed) else float(physics[changed[0], 0]))
    write_json(folder / "score.json", result)
    print(spec["case"], result["three_pole_success"], result["paired_crossings"], ticks, flush=True)
    return result


def collect_baseline(workers):
    cfg = protocol()
    with ProcessPoolExecutor(max_workers=workers, initializer=setup, initargs=("baseline",)) as pool:
        rows = list(pool.map(baseline, cfg["development"]))
    write_json(EXP / "baseline-results.json", rows)
    print("old dev success",sum(r["three_pole_success"] for r in rows),len(rows),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("register", "baseline"))
    cli.add_argument("--workers", type=int, default=8)
    options = cli.parse_args()
    if options.operation == "register":
        register()
    else:
        collect_baseline(options.workers)
