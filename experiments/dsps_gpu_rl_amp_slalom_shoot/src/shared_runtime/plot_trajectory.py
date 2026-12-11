"""Plot the recorded DSP route and continuous robot–ball distance."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--case", default="nominal")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads((args.run / "results.json").read_text())
    case = next(row for row in result["episodes"] if row["case"] == args.case)
    with np.load(args.run / case["trace"], allow_pickle=False) as trace:
        physical, route, poles, end = (trace[key] for key in ("physical", "route_xy", "poles_xy", "end"))
    seconds = np.r_[physical[:, 0], end[0]]
    robot = np.vstack((physical[:, 13:15], end[1:3]))
    ball = np.vstack((physical[:, 1:3], end[3:5]))
    gap = np.linalg.norm(robot - ball, axis=1)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.right": False,
                         "axes.spines.top": False, "axes.labelcolor": "#1f2531",
                         "axes.titlesize": 12, "font.size": 10, "text.color": "#1f2531"})
    fig, (path, distance) = plt.subplots(2, 1, figsize=(9, 6), layout="constrained",
                                        gridspec_kw={"height_ratios": [1.28, 1.]})
    fig.suptitle("Q1 DSP simulator rollout", fontsize=18, fontweight="semibold")
    path.plot(route[:, 0], route[:, 1], "--", color="#9098a6", linewidth=1.1, label="Course reference")
    path.plot(robot[:, 0], robot[:, 1], color="#2254a5", linewidth=1.8, label="Robot")
    path.plot(ball[:, 0], ball[:, 1], color="#bb550e", linewidth=1.9, label="Ball")
    path.scatter(poles[:, 0], poles[:, 1], marker="o", s=50, color="#1f2531", label="Poles", zorder=4)
    for i, (x, y) in enumerate(poles, start=1):
        path.annotate(str(i), (x, y), xytext=(3, 7), textcoords="offset points")
    path.axvline(route[-1, 0], color="#66717f", linewidth=.8, linestyle=":")
    path.annotate("Start", robot[0], xytext=(0, -15), textcoords="offset points", ha="center")
    path.annotate("Finish line", (route[-1, 0], max(robot[:, 1].max(), ball[:, 1].max())),
                  xytext=(4, 0), textcoords="offset points")
    path.set(xlabel="Field x (m)", ylabel="Field y (m)", aspect="equal")
    path.grid(alpha=.15)
    path.legend(loc="lower left", bbox_to_anchor=(0., 1.02), ncols=4, frameon=False)
    distance.plot(seconds, gap, color="#34746b", linewidth=1.6, label="Robot–ball distance")
    distance.axhline(.45, color="#826c65", linestyle="--", linewidth=.8, label="0.45 m limit")
    if case["joint_finish_s"] is not None:
        finish = case["joint_finish_s"]
        if case.get("scoring_stop_s") is not None:
            distance.axvspan(finish, seconds[-1], color="#8fb9a9", alpha=.27,
                             label="After scoring ends")
        else:
            distance.axvspan(finish, min(finish + 1., seconds[-1]), color="#8fb9a9", alpha=.27,
                             label="Required 1 s hold")
        distance.axvline(finish, color="#34665d", linewidth=.9, linestyle=":")
    distance.set(xlim=(0., seconds[-1]), ylim=(0., None), xlabel="Time from start (s)", ylabel="Distance (m)")
    distance.grid(alpha=.19)
    distance.legend(loc="upper left", ncols=3, frameon=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=165, facecolor="white")


if __name__ == "__main__":
    main()
