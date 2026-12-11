"""Sweep a single registered DSP pulse, pairing student and fixed motor replay."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


CASE = "ball-452-neg"
SCALES = (0., .5, 1., 2., 4.)
TRACE_KEYS = ("qpos", "qvel", "motor_actions", "physical", "shoe_force", "floor_vertical")


def digest_trace(trace, tick=None):
    digest = hashlib.sha256()
    for key in TRACE_KEYS:
        samples = trace[key]
        if tick is not None:
            count = tick + 1 if key in ("qpos", "qvel", "motor_actions") else 10 * tick
            samples = samples[:count]
        digest.update(key.encode())
        digest.update(str(samples.shape).encode())
        digest.update(samples.dtype.str.encode())
        digest.update(np.ascontiguousarray(samples).tobytes())
    return digest.hexdigest()


def capture_trial(runner, sensors, offset, controller, pulse):
    from sim import episode

    calls = []
    native_step = runner.native

    def audited_step(env, target):
        wrench = env.d.xfrc_applied
        for body in np.flatnonzero(np.any(wrench, axis=1)):
            calls.append(dict(time_s=float(env.d.time), body_id=int(body), wrench=wrench[body].tolist()))
        return native_step(env, target)

    runner.native = audited_step
    try:
        trace = episode(runner, offset, controller, sensors=sensors, pulse=pulse)
    finally:
        runner.native = native_step
    return trace, calls


def sweep(out, replays):
    from push_imu import ImuSensors, make_imu_runner
    from push_runs import ROOT_RUN, REFERENCE, read_protocol, sha256, write_json
    from push_student import PushStudent
    from sim import DT, Pulse, compact_score

    protocol = read_protocol()
    source = next(row for row in protocol["heldout"] if row["case"] == CASE)["pulse"]
    if source["target"] != "ball" or protocol["pulse_duration_s"] != DT:
        raise ValueError("The registered 1× condition differs from the requested ball pulse")
    weights = ROOT_RUN / "push-student/student.npz"
    locked = (ROOT_RUN / "heldout-lock.sha256").read_text().splitlines()[0].split()[0]
    if sha256(weights) != locked:
        raise ValueError("Student weights differ from the frozen push experiment")
    with np.load(REFERENCE, allow_pickle=False) as demonstration:
        fixed_motor = demonstration["motor_actions"]

    out.mkdir(parents=True)
    runner = make_imu_runner(out / "plant")
    sensors = ImuSensors()
    student = PushStudent(weights)
    offset = np.asarray(protocol["offset_m"])
    ball = int(runner.env.m.geom_bodyid[runner.env.ball])
    mass = float(runner.env.m.body_mass[ball])
    onset = source["tick"] * DT
    reference_vel = np.asarray(source["velocity_delta"], dtype=np.float64)
    reference_impulse = mass * reference_vel
    manifest = dict(
        reference_case=CASE, offset_forward_left_m=offset.tolist(),
        force_body=runner.env.m.body(ball).name, target_mass_kg=mass,
        onset_tick=source["tick"], onset_s=onset, duration_s=DT,
        direction_xy_unit=(reference_impulse / np.linalg.norm(reference_impulse)).tolist(),
        impulse_vector_at_1x_Ns=reference_impulse.tolist(),
        impulse_at_1x_Ns=float(np.linalg.norm(reference_impulse)),
        scales=list(SCALES), replays_per_arm_per_scale=replays,
        referee=protocol["referee"], referee_sha256=protocol["referee_sha256"],
        student_weights=str(weights.relative_to(ROOT_RUN.parent.parent)), student_sha256=locked,
        scoring_protocol_sha256=sha256(ROOT_RUN / "protocol.json"),
        repeat_design="Fresh exact resets with deterministic physics and no randomized nuisance factors",
    )
    write_json(out / "manifest.json", manifest)

    def learned(tick, obs):
        return student.act(obs.body)

    def replay(tick, obs):
        return fixed_motor[tick]

    levels, all_trials = [], []
    try:
        for scale in SCALES:
            pulse = None if scale == 0 else Pulse(source["tick"], source["target"], tuple(scale * reference_vel))
            level_trials = []
            for repetition in range(1, replays + 1):
                for arm, controller in (("student", learned), ("fixed", replay)):
                    student.reset()
                    trace, calls = capture_trial(runner, sensors, offset, controller, pulse)
                    if scale:
                        expected_wrench = np.r_[reference_impulse * scale / DT, np.zeros(4)]
                        if (len(calls) != 1 or calls[0]["body_id"] != ball or
                                abs(calls[0]["time_s"] - onset) > 1e-9 or
                                not np.allclose(calls[0]["wrench"], expected_wrench, atol=1e-14, rtol=1e-13)):
                            raise RuntimeError(f"Applied wrench differs from protocol: {calls}")
                    elif calls:
                        raise RuntimeError(f"A wrench was applied in the unpushed condition: {calls}")
                    result = compact_score(trace, referee_version=protocol["referee"])
                    trace_path = out / f"{scale:g}x-{arm}-{repetition:02d}.npz"
                    np.savez_compressed(trace_path, **trace)
                    row = dict(result, scale=scale, arm=arm, repetition=repetition, trace=trace_path.name,
                               applied_force=calls, digest=digest_trace(trace),
                               prefix_digest=digest_trace(trace, source["tick"]))
                    level_trials.append(row)
                    all_trials.append(row)
            levels.append(dict(scale=scale, impulse_Ns=float(np.linalg.norm(reference_impulse) * scale),
                               arms={arm: tally(level_trials, arm) for arm in ("student", "fixed")}))
            print(json.dumps(levels[-1]), flush=True)
    finally:
        sensors.close()

    if len({r["prefix_digest"] for r in all_trials}) != 1:
        raise RuntimeError("The paired trials differed before the pulse")
    manifest.update(pulse_prefix_bit_exact=True, all_replays_bit_exact=True)
    write_json(out / "results.json", dict(protocol=manifest, levels=levels, trials=all_trials))


def tally(rows, arm):
    selected = [r for r in rows if r["arm"] == arm]
    if len({r["digest"] for r in selected}) != 1:
        raise RuntimeError(f"The exact replays differed for {arm} at {selected[0]['scale']:g}×")
    passed = sum(r["three_pole_success"] for r in selected)
    return dict(passed=passed, replays=len(selected), rate=passed / len(selected))


def plot(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = json.loads((out / "results.json").read_text())
    protocol, levels = results["protocol"], results["levels"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.right": False,
                         "axes.spines.top": False, "font.size": 11, "text.color": "#252e38"})
    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    fig.suptitle("Q1 DSP impulse sweep", fontsize=18, fontweight="semibold")
    positions = np.arange(len(levels))
    width = .32
    for arm, shift, color, label in (("student", -.19, "#26775f", "Student"),
                                      ("fixed", .19, "#436b9a", "Fixed actions")):
        bins = [level["arms"][arm] for level in levels]
        values = [100 * row["rate"] for row in bins]
        ax.bar(positions + shift, values, width=width, color=color, label=label, zorder=3)
        for center, value, row in zip(positions + shift, values, bins):
            if value == 0:
                ax.hlines(0., center - width * .43, center + width * .43, color=color,
                          linewidth=2.6, clip_on=False, zorder=5)
            ax.text(center, value + 2.8, f"{row['passed']}/{row['replays']}", ha="center",
                    va="bottom", color=color, fontweight="semibold")
    ax.set_title(f"Ball push at {protocol['onset_s']:.2f} s, {protocol['duration_s'] * 1000:g} ms · "
                 f"{protocol['referee']}", fontsize=11, loc="left", pad=13)
    ax.set_xticks(positions, [f"{'No push' if row['scale'] == 0 else format(row['scale'], 'g') + '×'}\n"
                            f"{1000 * row['impulse_Ns']:.3f}" for row in levels])
    ax.set(xlabel="Impulse magnitude (mN·s)", ylabel="Complete pass rate (%)",
           ylim=(0., 112.), yticks=np.arange(0., 101., 25.))
    ax.grid(axis="y", alpha=.19)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.205), ncols=2, frameon=False)
    fig.savefig(out / "pass-rate.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--replays", type=int, default=3)
    cli.add_argument("--plot", action="store_true")
    options = cli.parse_args()
    if options.replays < 1:
        cli.error("--replays must be positive")
    if options.plot:
        plot(options.out)
    else:
        sweep(options.out, options.replays)
