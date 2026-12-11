"""Summarize registered Q1 push evaluations and plot a paired physical trace."""

import argparse
from pathlib import Path
import json
import statistics

import numpy as np


def read(path):
    return json.loads(path.read_text())


def rates(path):
    result = read(path / "results.json")
    rows = [r for r in result["episodes"] if r["pulse"]]
    return dict(file=str(path / "results.json"), nominal_passed=result["nominal_success"],
                passes=result["push_successes"], trials=result["pushes"],
                conditions={r["case"]: r["three_pole_success"] for r in rows},
                pelvis=sum(r["three_pole_success"] and r["pulse"]["target"] == "pelvis" for r in rows),
                ball=sum(r["three_pole_success"] and r["pulse"]["target"] == "ball" for r in rows),
                early_passes=sum(r["three_pole_success"] and r["pulse"]["tick"] < 350 for r in rows),
                early_trials=sum(r["pulse"]["tick"] < 350 for r in rows),
                prefinish_falls=sum(r["diagnostics"]["prefinish_fall"] for r in rows),
                identical_prefixes=sum(r["diagnostics"]["fixed_prefix_bit_exact"] for r in rows))


def analysis(path):
    cases = read(path / "results.json")["episodes"]
    rows = [r for r in cases if r["pulse"] and r["pulse"]["target"] == "pelvis"]
    d = [r["diagnostics"] for r in rows]

    def median_delay(key):
        values = [r[key] - r["onset_s"] for r in d if r[key] is not None]
        return round(statistics.median(values), 4)

    return dict(trials=len(rows),
                support_change_before_shoe_ball_change=sum(r["different_floor_support_s"] is not None and
                    r["different_shoe_ball_contact_s"] is not None and
                    r["different_floor_support_s"] < r["different_shoe_ball_contact_s"] for r in d),
                first_support_change_median_delay_s=median_delay("different_floor_support_s"),
                first_shoe_ball_change_median_delay_s=median_delay("different_shoe_ball_contact_s"))


def plot(root, summary, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.right": False,
                         "axes.spines.top": False, "text.color": "#202936", "font.size": 10})
    fig, (score, trace) = plt.subplots(2, 1, figsize=(8.6, 6.6), layout="constrained",
                                       gridspec_kw={"height_ratios": [1., 1.12]})
    fig.suptitle("Q1 DSP · fixed-ball push tests", fontsize=19, fontweight="semibold")
    labels = ["Fixed motor replay", "Previous RGB student", "Previous body-only student", "Trained IMU student"]
    palette = ["#677281", "#4576a9", "#7a6799", "#26775f"]
    codes = ["replay", "v1-sensor", "v1-body", "candidate"]
    for index, (label, code, color) in enumerate(zip(labels, codes, palette)):
        value = summary["heldout"][code]["passes"]
        score.barh(index, value, color=color, height=.58)
        score.text(value + .27, index, f"{value}/24", va="center", fontweight="medium")
    score.set(yticks=list(range(len(labels))), yticklabels=labels, xlim=(0, 24), xticks=(0, 6, 12, 18, 24),
              xlabel="Complete passes on 24 registered pushes")
    score.invert_yaxis()
    score.set_axisbelow(True)
    score.grid(axis="x", alpha=.19)

    case = "ball-452-neg"
    for label, code, color in (("Previous RGB student", "v1-sensor", palette[1]),
                               ("Trained IMU student", "candidate", palette[3])):
        folder = root / f"heldout-{code}"
        result = read(folder / "results.json")
        row = next(r for r in result["episodes"] if r["case"] == case)
        with np.load(folder / row["trace"], allow_pickle=False) as payload:
            physical = payload["physical"]
            t0 = row["pulse"]["tick"] * .02
            end = row["scoring_stop_s"]
            at = (physical[:, 0] >= t0 - .30) & (physical[:, 0] <= end)
            gap = np.linalg.norm(physical[at, 13:15] - physical[at, 1:3], axis=1)
            trace.plot(physical[at, 0] - t0, gap, label=label, color=color, linewidth=1.8)
            mark = "Finish" if row["three_pole_success"] else "Stopped"
            trace.plot(physical[at, 0][-1] - t0, gap[-1], marker="o", markersize=5, color=color)
            trace.annotate(mark, (physical[at, 0][-1] - t0, gap[-1]), xytext=(7, 0),
                           textcoords="offset points", color=color, va="center")
    trace.axvline(0., linewidth=1., linestyle=":", color="#536475")
    trace.axhline(.45, linewidth=.9, linestyle="--", color="#9a6b59", label="0.45 m limit")
    trace.set(title="One held-out ball push at 9.04 s", xlabel="Time relative to push (s)",
              ylabel="Robot–ball gap (m)", xlim=(-.35, 2.88), ylim=(0., None))
    trace.grid(alpha=.15)
    trace.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0., 1.12))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=165, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    root = args.root
    names = ("replay", "v1-sensor", "v1-body", "candidate")
    summary = dict(protocol=read(root / "protocol.json"),
                   development={name: rates(root / f"dev-{name}") for name in names},
                   heldout={name: rates(root / f"heldout-{name}") for name in (*names, "no-accel")},
                   early_support_analysis=analysis(root / "dev-v1-sensor"),
                   referee_review=read(root / "referee-review.json"),
                   sensor_audit=read(root / "sensor-audit.json"))
    old, new = summary["heldout"]["v1-sensor"], summary["heldout"]["candidate"]
    summary["matched_added_passes"] = [k for k, v in new["conditions"].items() if v and not old["conditions"][k]]
    summary["matched_lost_passes"] = [k for k, v in old["conditions"].items() if v and not new["conditions"][k]]
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.plot:
        plot(root, summary, args.plot)


if __name__ == "__main__":
    main()
