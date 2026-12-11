"""Audit and summarize the DSP boundary and final paired acceptance matrix."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


KINDS = ("both_pass", "rescued", "lost", "both_fail")
STAGES = {"early": "Before pole 1", "mid": "Midcourse foot switch", "late": "After pole 3"}
ARMS = ("student", "fixed")


def read(path):
    return json.loads(path.read_text())


def passed(row, arm):
    return row["arms"][arm]["three_pole_success"]


def counts(rows):
    results = {kind: sum(row["paired_outcome"] == kind for row in rows) for kind in KINDS}
    after_finish_falls = {f"{arm}_passed_then_fell": sum(passed(r, arm) and
                            r["arms"][arm]["first_fall_s"] is not None and
                            r["arms"][arm]["first_fall_s"] > r["arms"][arm]["scoring_stop_s"] for r in rows)
                          for arm in ARMS}
    return dict(cases=len(rows), student_passes=results["both_pass"] + results["rescued"],
                fixed_passes=results["both_pass"] + results["lost"], **results, **after_finish_falls)


def grouped_bounds(rows):
    groups = {}
    for row in rows:
        c = row["condition"]
        key = (c["stage"], c["tick"], c["target"], c["direction"])
        groups.setdefault(key, []).append(row)
    boundaries = []
    for (stage, tick, target, direction), values in sorted(groups.items(), key=lambda entry: entry[0][1:]):
        values.sort(key=lambda row: row["condition"]["scale"])
        report = dict(stage=stage, tick=tick, time_s=round(tick * .02, 2), target=target,
                      direction=direction, tested_scales=[0., *[r["condition"]["scale"] for r in values]])
        for arm in ARMS:
            good = [0., *[r["condition"]["scale"] for r in values if passed(r, arm)]]
            failed = [r["condition"]["scale"] for r in values if not passed(r, arm)]
            report[arm] = dict(pass_scales=good, fail_scales=failed,
                               later_pass_after_failure=bool(failed and max(good) > min(failed)))
        boundaries.append(report)
    return boundaries


def write_csv(path, sets):
    with path.open("w", newline="") as handle:
        columns = ["bank", "case_id", "stage", "tick", "time_s", "target", "direction", "duration_s", "scale",
                   "impulse_Ns", "impulse_x_Ns", "impulse_y_Ns", "student_pass", "fixed_pass", "paired_outcome",
                   "student_finish_s", "fixed_finish_s", "student_fall_s", "fixed_fall_s",
                   "student_failures", "fixed_failures", "before_sha256"]
        output = csv.DictWriter(handle, fieldnames=columns)
        output.writeheader()
        for bank, rows in sets.items():
            for row in rows:
                c, arms = row["condition"], row["arms"]
                record = {key: c[key] for key in ("case_id", "stage", "tick", "target", "direction", "scale")}
                record.update(bank=bank, time_s=None if c["tick"] is None else round(c["tick"] * .02, 2),
                              duration_s=0. if c["tick"] is None else .02, impulse_Ns=row["impulse_Ns"],
                              impulse_x_Ns=row["impulse_xy_Ns"][0], impulse_y_Ns=row["impulse_xy_Ns"][1],
                              paired_outcome=row["paired_outcome"], before_sha256=row["before_sha256"])
                for arm, result in arms.items():
                    record[f"{arm}_pass"] = result["three_pole_success"]
                    record[f"{arm}_finish_s"] = result["joint_finish_s"]
                    record[f"{arm}_fall_s"] = result["first_fall_s"]
                    record[f"{arm}_failures"] = " | ".join(result["failures"])
                output.writerow(record)


def plot_development(out, sets):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    colors = ("#86b7df", "#78c2a4", "#efa580", "#e3e6ea")
    names = ("Both pass", "Student only", "Fixed actions only", "Both fail")
    tokens = ("Both", "S", "F", "·")
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#172632", "font.size": 10})
    fig = plt.figure(figsize=(10.0, 8.55), layout="constrained")
    fig.suptitle("Q1 DSP disturbance boundaries", fontsize=18, fontweight="semibold")
    layout = fig.add_gridspec(3, 2, height_ratios=(.28, 2.45, 1.2))
    legend = fig.add_subplot(layout[0, :])
    legend.set_axis_off()
    legend.legend(handles=[Patch(facecolor=color, edgecolor="none", label=label)
                            for color, label in zip(colors, names)], loc="center", ncols=4, frameon=False)

    def grid(ax, array, xticks, yticks):
        values = np.asarray(array)
        ax.imshow(values, aspect="auto", cmap=ListedColormap(colors), vmin=-.5, vmax=3.5)
        ax.set_xticks(np.arange(len(xticks)), xticks)
        ax.set_yticks(np.arange(len(yticks)), yticks)
        ax.set_xticks(np.arange(-.5, len(xticks), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(yticks), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for row, col in np.ndindex(values.shape):
            ax.text(col, row, tokens[values[row, col]], ha="center", va="center", fontsize=9)

    doses = (.5, 1, 2, 4)
    coarse = {tuple(r["condition"][key] for key in ("stage", "target", "direction", "scale")):
              KINDS.index(r["paired_outcome"]) for r in sets["stage"]}
    coordinates = [(stage, body, sign) for stage in STAGES for body in ("ball", "pelvis") for sign in ("A", "B")]
    labels = [f"{STAGES[stage]}  /  {target} {sign}" for stage, target, sign in coordinates]
    ax = fig.add_subplot(layout[1, :])
    grid(ax, [[coarse[(*coords, dose)] for dose in doses] for coords in coordinates],
         [f"{dose:g}×" for dose in doses], labels)
    ax.set_title("Three registered gait stages · both pass without a push", loc="left", fontsize=12, pad=9)

    dense = {(r["condition"]["tick"], r["condition"]["direction"], r["condition"]["scale"]):
             KINDS.index(r["paired_outcome"]) for r in sets["density"]}
    ticks = sorted({r["condition"]["tick"] for r in sets["density"]})
    levels = sorted({r["condition"]["scale"] for r in sets["density"]})
    for index, direction in enumerate(("A", "B")):
        ax = fig.add_subplot(layout[2, index])
        grid(ax, [[dense[(tick, direction, amount)] for amount in levels] for tick in ticks],
             [f"{amount:g}" for amount in levels], [f"{tick * .02:.2f}" for tick in ticks])
        ax.set_title(f"9.04 s ball push, direction {direction}", loc="left", fontsize=11, pad=7)
        ax.set(xlabel="Impulse multiplier", ylabel="Onset (s)")
    fig.savefig(out / "development-boundaries.png", dpi=155, facecolor="white")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    out = args.out
    design = read(out / "design.json")
    frozen = read(out / "freeze.json")
    for file, digest in frozen["inputs"].items():
        if hashlib.sha256((out / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen design data differs: {file}")
    sets = {key: read(out / f"{key}-results.json") for key in ("nominal", "density", "stage", "refined", "holdout")}
    for bank in ("density", "stage", "holdout"):
        if [r["condition"] for r in sets[bank]] != design[bank]:
            raise ValueError(f"Completed {bank} differs from its registered cases")
    development_keys = {(r["condition"]["tick"], r["condition"]["target"], tuple(r["condition"]["velocity_delta"]))
                        for bank in ("density", "stage", "refined") for r in sets[bank]}
    heldout = sets["holdout"]
    heldout_keys = {(r["condition"]["tick"], r["condition"]["target"], tuple(r["condition"]["velocity_delta"])) for r in heldout}
    if len(heldout_keys) != len(heldout) or heldout_keys & development_keys:
        raise ValueError("Holdout conditions are duplicated or intersect the development matrix")
    by_stage_target = {stage: {target: counts([r for r in heldout if r["condition"]["stage"] == stage and
                                                r["condition"]["target"] == target])
                                for target in ("ball", "pelvis")} for stage in STAGES}
    report = dict(holdout=counts(heldout), holdout_by_stage_target=by_stage_target,
                  holdout_by_dose={f"{dose:g}x": counts([r for r in heldout if r["condition"]["scale"] == dose])
                                   for dose in (.5, 1., 2., 4.)},
                  dev_totals={name: counts(sets[name]) for name in ("nominal", "stage", "refined", "density")},
                  boundaries=grouped_bounds(sets["stage"] + sets["refined"]),
                  dense_bounds=grouped_bounds(sets["density"]),
                  rescued_case_ids=[r["condition"]["case_id"] for r in heldout if r["paired_outcome"] == "rescued"],
                  lost_case_ids=[r["condition"]["case_id"] for r in heldout if r["paired_outcome"] == "lost"],
                  contact_context=design["contact_context"], nominal_marks=design["nominal_marks"],
                  student_sha256=design["student_sha256"], referee=design["referee"],
                  register_sha256=frozen["inputs"]["design.json"], all_pulse_prefixes_verified=True)
    if (out / "window-results.json").exists():
        window = read(out / "window-registration.json")
        sets["window"] = read(out / "window-results.json")
        if [r["condition"] for r in sets["window"]] != window["conditions"]:
            raise ValueError("Supplemental results differ from their registration")
        report["supplemental_window"] = dict(overall=counts(sets["window"]),
            stages=[dict(tick=tick, target=target, **counts([r for r in sets["window"]
                        if r["condition"]["tick"] == tick and r["condition"]["target"] == target]))
                    for tick in sorted(int(k) for k in window["nominal_contact_context"]) for target in ("ball", "pelvis")],
            nominal_contact_context=window["nominal_contact_context"],
            rescued_case_ids=[r["condition"]["case_id"] for r in sets["window"] if r["paired_outcome"] == "rescued"],
            lost_case_ids=[r["condition"]["case_id"] for r in sets["window"] if r["paired_outcome"] == "lost"])
    (out / "boundary-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    write_csv(out / "paired-trials.csv", sets)
    plot_development(out, sets)


if __name__ == "__main__":
    main()
