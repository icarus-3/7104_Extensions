"""Versioned referee post-pole3-finish-v2 alongside frozen joint-finish-v1.

Rule change requested by user:
  After the ball passes Pole 3 (x = GATES[2, 0] = 1.839 m with valid left-side
  clearance [0.23, 0.85] m), ball control is no longer required: only both the
  robot and the ball crossing the finish line (x = END[0] = 2.9224544 m)
  without falling or hitting a pole within 13.5 s are required.

Note: Frozen src/finish_referee.py (joint-finish-v1) is kept completely untouched.
Every score call returns post-pole3-finish-v2 (primary), post-pole3-finish-v2-lane
(auxiliary with +-0.50 m terminal lane), and joint-finish-v1 (frozen strict baseline).
"""

from pathlib import Path
import sys
import numpy as np

LAB = Path(__file__).resolve().parents[3]
for p in (str(LAB / "vendor" / "agentic" / "truth-s-stitch"), str(LAB / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from score_course import (
    CONTROL_RADIUS,
    END,
    END_HALF_WIDTH,
    GATES,
    ORIGIN,
    TIME_LIMIT,
    TOL,
    crossing,
    gate_result,
    score_course,
    touches,
)
from finish_referee import JOINT_FINISH_REFEREE, score_at_finish

POST_POLE3_REFEREE = "post-pole3-finish-v2"
POST_POLE3_LANE_REFEREE = "post-pole3-finish-v2-lane"


def score_v2_from_trace(trace, legacy=None):
    """Score a full or compact trace under post-pole3-finish-v2, v2-lane, and joint-finish-v1."""
    has_samples = "samples" in trace
    if legacy is None and has_samples:
        legacy = score_course(trace)

    physical = np.asarray(trace["physical"], dtype=np.float64)[:, :15]
    if has_samples:
        end = np.asarray(trace["samples"], dtype=np.float64)[-1, :5]
    else:
        end = np.asarray(trace["end"], dtype=np.float64)[:5]

    time = np.r_[physical[:, 0], end[0]]
    robot = np.vstack((physical[:, 13:15], end[1:3]))
    ball = np.vstack((physical[:, 1:3], end[3:5]))

    if legacy is not None:
        ends = legacy["finish"]
        joint = legacy["joint_finish_s"]
        orig = legacy["conditions"]
        course_start = bool(orig["course_start"])
        clean_ball_start = bool(orig["clean_ball_start"])
        terminal_line = bool(orig["terminal_line"])
        terminal_lane = bool(orig["terminal_lane"])
        within_13_5s = bool(orig["within_13_5s"])
        v1 = score_at_finish(trace, legacy)
    else:
        ends = {}
        for name, pos in (("robot", robot), ("ball", ball)):
            when, y = crossing(time, pos, END[0])
            ends[name] = dict(cross_s=when, y_m=y)
        times = [r["cross_s"] for r in ends.values()]
        joint = None if None in times else max(times)
        frame = int(np.asarray(trace["reference_start_frame"]).item()) if "reference_start_frame" in trace else 0
        course_start = bool(frame == 0 and np.linalg.norm(robot[0] - ORIGIN) < 0.001)
        clean_ball_start = bool(
            int(physical[0, 5]) == 0 and int(physical[0, 6]) == 0 and np.linalg.norm(physical[0, 3:5]) <= 1e-7
        )
        terminal_line = joint is not None
        terminal_lane = all(
            r["y_m"] is not None and abs(r["y_m"] - END[1]) <= END_HALF_WIDTH + TOL for r in ends.values()
        )
        within_13_5s = joint is not None and joint <= TIME_LIMIT + TOL
        v1 = None

    stop = float(time[-1]) if joint is None else float(joint)
    endpoint = int(np.searchsorted(time, stop, side="left"))
    prefix_time = np.r_[time[:endpoint], stop]
    prefix_robot = np.vstack((robot[:endpoint], [np.interp(stop, time, robot[:, d]) for d in range(2)]))
    prefix_ball = np.vstack((ball[:endpoint], [np.interp(stop, time, ball[:, d]) for d in range(2)]))

    cutoff = int(np.searchsorted(physical[:, 0], stop + TOL, side="right"))
    prefix_physical = physical[:cutoff]
    foot_events = touches(prefix_physical, float(np.median(np.diff(time))))
    gates = [
        gate_result(prefix_time, prefix_robot, prefix_ball, pole, 1 if i % 2 == 0 else -1, foot_events)
        for i, pole in enumerate(GATES[:3])
    ]

    gap = np.linalg.norm(prefix_robot - prefix_ball, axis=1)
    p3_ball_passed = bool(gates[2]["ball"]["passed"])
    p3_robot_passed = bool(gates[2]["robot"]["passed"])
    p3_ball_cross_s = gates[2]["ball"]["cross_s"] if p3_ball_passed else None
    p3_robot_cross_s = gates[2]["robot"]["cross_s"] if p3_robot_passed else None

    if p3_ball_cross_s is not None:
        pre_p3_mask = prefix_time <= p3_ball_cross_s + TOL
    else:
        pre_p3_mask = np.ones_like(prefix_time, dtype=bool)

    loss_pre_p3 = np.flatnonzero(gap[pre_p3_mask] > CONTROL_RADIUS + TOL)
    loss_all = np.flatnonzero(gap > CONTROL_RADIUS + TOL)

    gates_v2_ok = bool(gates[0]["passed"] and gates[1]["passed"] and p3_robot_passed and p3_ball_passed)
    gates_v1_ok = bool(all(g["passed"] for g in gates))
    no_fall = not bool(prefix_physical[:, 8].any())
    no_pole_contact = not bool(prefix_physical[:, 7].any())

    cond_v2 = dict(
        course_start=course_start,
        clean_ball_start=clean_ball_start,
        gates_pre_pole3=gates_v2_ok,
        possession_pre_pole3=not len(loss_pre_p3),
        no_fall=no_fall,
        no_pole_contact=no_pole_contact,
        terminal_line=terminal_line,
        within_13_5s=within_13_5s,
    )
    failures_v2 = [k for k, ok in cond_v2.items() if not ok]
    passed_v2 = not failures_v2
    passed_v2_lane = bool(passed_v2 and terminal_lane)

    if v1 is None:
        cond_v1 = dict(
            course_start=course_start,
            clean_ball_start=clean_ball_start,
            gates_and_touch_chains=gates_v1_ok,
            continuous_possession=not len(loss_all),
            no_fall=no_fall,
            no_pole_contact=no_pole_contact,
            terminal_line=terminal_line,
            terminal_lane=terminal_lane,
            within_13_5s=within_13_5s,
        )
        failures_v1 = [k for k, ok in cond_v1.items() if not ok]
        passed_v1 = not failures_v1
    else:
        failures_v1 = list(v1["failures"])
        passed_v1 = bool(v1["passed"])

    paired_crossings = sum(1 for g in gates if g["robot"]["passed"] and g["ball"]["passed"])
    poles_v2 = int(gates[0]["passed"]) + int(gates[1]["passed"]) + int(p3_robot_passed and p3_ball_passed)
    fall_idx = np.flatnonzero(prefix_physical[:, 8])
    pole_idx = np.flatnonzero(prefix_physical[:, 7])

    return dict(
        referee=POST_POLE3_REFEREE,
        passed=passed_v2,
        passed_v2=passed_v2,
        passed_v2_lane=passed_v2_lane,
        passed_v1=passed_v1,
        conditions_v2=cond_v2,
        failures_v2=failures_v2,
        failures_v1=failures_v1,
        terminal_lane_ok=terminal_lane,
        poles_v2=poles_v2,
        paired_crossings=paired_crossings,
        p3_ball_passed=p3_ball_passed,
        p3_robot_passed=p3_robot_passed,
        p3_ball_cross_s=p3_ball_cross_s,
        p3_robot_cross_s=p3_robot_cross_s,
        joint_finish_s=joint,
        scoring_stop_s=stop,
        max_gap_pre_p3_m=float(gap[pre_p3_mask].max()),
        max_gap_all_m=float(gap.max()),
        first_loss_pre_p3_s=None if not len(loss_pre_p3) else float(prefix_time[loss_pre_p3[0]]),
        first_loss_all_s=None if not len(loss_all) else float(prefix_time[loss_all[0]]),
        first_fall_s=None if not len(fall_idx) else float(prefix_physical[fall_idx[0], 0]),
        first_pole_contact_s=None if not len(pole_idx) else float(prefix_physical[pole_idx[0], 0]),
        robot_end_y_m=ends["robot"]["y_m"],
        ball_end_y_m=ends["ball"]["y_m"],
        robot_end_x_m=float(robot[-1, 0]),
        ball_end_x_m=float(ball[-1, 0]),
        steps=int(len(prefix_physical) // 10),
    )


if __name__ == "__main__":
    # Self-test against nominal trace
    nom_trace = LAB / "runs" / "neon-multistep-01" / "acceptance" / "regression" / "nominal-fixed.npz"
    with np.load(nom_trace, allow_pickle=False) as d:
        s = score_v2_from_trace(d)
    assert s["passed_v2"] and s["passed_v2_lane"] and s["passed_v1"], f"Nominal failed: {s}"
    print(f"referee_v2 self-test OK on nominal: joint_finish_s={s['joint_finish_s']:.6f}, p3_ball={s['p3_ball_cross_s']:.4f}, v2={s['passed_v2']}, v2_lane={s['passed_v2_lane']}, v1={s['passed_v1']}")
