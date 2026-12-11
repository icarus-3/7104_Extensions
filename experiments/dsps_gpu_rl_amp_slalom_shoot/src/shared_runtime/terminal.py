"""Fit a proprioceptive settling head on real rollouts after the third pole."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from residual_student import ResidualStudent
from sim import DT, Pulse, Q1Runner, ROOT, Sensors, compact_score, episode


def terminal_action(action, body, tick, config):
    if tick < config["start"]:
        return action
    progress = np.clip((tick - config["start"] + 1) / config["ramp"], 0., 1.)
    weight = progress * progress * (3. - 2. * progress) * config["blend"]
    stand = np.asarray(config["target"], dtype=float).copy()
    last = body[-1]
    gx, gy = last[44:46]
    roll_rate, pitch_rate = last[47:49]
    stand[[4, 10]] += config["balance"] * np.clip(.85 * gx + .075 * pitch_rate, -.4, .4)
    stand[[5, 11]] += config["balance"] * np.clip(-.75 * gy + .065 * roll_rate, -.4, .4)
    return action + weight * (stand - action)


def search(args):
    args.out.mkdir(parents=True)
    runner = Q1Runner(args.out / "plant")
    sensors = Sensors(runner)
    student = ResidualStudent(args.weights)
    with np.load(ROOT / "assets/full-course-147.npz", allow_pickle=False) as demo:
        offset, q = demo["offset"], demo["qpos"]
    scale = runner.env.source.action_scale
    zero = runner.env.source.zero
    official_goal = runner.env.original_case.qpos[-1, 7:29]
    poses = {"course-end": (official_goal - zero) / scale,
             "slow-reference": (q[643:649, 7:29].mean(axis=0) - zero) / scale}
    trials = [("nominal", None), ("dev-ball-503", Pulse(503, "ball", (.002, -.002))),
              ("dev-pelvis-552", Pulse(552, "pelvis", (.0012, -.001))),
              ("dev-ball-563", Pulse(563, "ball", (.0015, -.001)))]

    def control(tick, obs):
        return student.act(obs.seconds, obs.body, obs.rgb)

    prefix_step = 612
    saved = []
    try:
        for name, pulse in trials:
            prefix = episode(runner, offset, control, sensors=sensors, pulse=pulse, steps=prefix_step)
            if len(prefix["motor_actions"]) != prefix_step:
                print(f"{name} ended before settling is possible", flush=True)
                continue
            saved.append((name, prefix, runner.snapshot(), sensors.history.copy(), sensors.rgb.copy()))
        configurations = [dict(start=0, ramp=1, blend=0., target=poses["course-end"].tolist(), balance=0., pose="baseline")]
        for pose, start, ramp, blend in itertools.product(poses, (616, 622, 629), (14, 26), (.55, .9)):
            configurations.append(dict(start=start, ramp=ramp, blend=blend, target=poses[pose].tolist(),
                                       balance=1., pose=pose))
        records = []
        for idx, config in enumerate(configurations):
            outcomes = []

            def adjusted(tick, obs):
                return terminal_action(control(tick, obs), obs.body, tick, config)

            for name, prefix, state, history, rgb in saved:
                runner.restore(state)
                sensors.history[:] = history
                sensors.rgb = rgb.copy()
                trace = episode(runner, offset, adjusted if idx else control, sensors=sensors, prefix=prefix)
                score = compact_score(trace)
                score["case"] = name
                outcomes.append(score)
            record = dict(config=config, index=idx, results=outcomes)
            records.append(record)
            print(idx, config["pose"], config["start"], config["ramp"], config["blend"],
                  [(row["case"], row["three_pole_success"], round(row["steps"] * DT, 2)) for row in outcomes],
                  flush=True)
    finally:
        sensors.close()
    (args.out / "sweep.json").write_text(json.dumps(records, indent=2) + "\n")
    winner = max(records, key=lambda row: (row["results"][0]["three_pole_success"],
                 sum(x["three_pole_success"] for x in row["results"]), -row["index"]))
    (args.out / "selected.json").write_text(json.dumps(winner, indent=2) + "\n")
    print("Selected", winner["index"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    search(parser.parse_args())
