"""DSP acceptance with the scoring window ending at joint finish."""

import numpy as np

from score_course import CONTROL_RADIUS, GATES, TOL, gate_result, touches


JOINT_FINISH_REFEREE = "joint-finish-v1"
LEGACY_REFEREE = "legacy-v1"


def score_at_finish(trace, legacy):
    """Apply the experiment's finish rules to the existing 500 Hz trajectory."""
    physical = np.asarray(trace["physical"], dtype=np.float64)[:, :15]
    if "samples" in trace:
        end = np.asarray(trace["samples"], dtype=np.float64)[-1, :5]
    else:
        end = np.asarray(trace["end"], dtype=np.float64)[:5]
    time = np.r_[physical[:, 0], end[0]]
    robot = np.vstack((physical[:, 13:15], end[1:3]))
    ball = np.vstack((physical[:, 1:3], end[3:5]))

    joint = legacy["joint_finish_s"]
    stop = float(time[-1]) if joint is None else joint
    endpoint = int(np.searchsorted(time, stop, side="left"))
    prefix_time = np.r_[time[:endpoint], stop]
    prefix_positions = []
    for track in (robot, ball):
        finish = [np.interp(stop, time, track[:, dim]) for dim in range(2)]
        prefix_positions.append(np.vstack((track[:endpoint], finish)))
    prefix_robot, prefix_ball = prefix_positions

    cutoff = int(np.searchsorted(physical[:, 0], stop + TOL, side="right"))
    prefix_physical = physical[:cutoff]
    foot_events = touches(prefix_physical, float(np.median(np.diff(time))))
    gates = [gate_result(prefix_time, prefix_robot, prefix_ball, pole,
                         1 if i % 2 == 0 else -1, foot_events)
             for i, pole in enumerate(GATES[:legacy["n_poles"]])]
    gap = np.linalg.norm(prefix_robot - prefix_ball, axis=1)
    loss = np.flatnonzero(gap > CONTROL_RADIUS + TOL)

    original = legacy["conditions"]
    conditions = dict(
        course_start=original["course_start"],
        clean_ball_start=original["clean_ball_start"],
        gates_and_touch_chains=all(pole["passed"] for pole in gates),
        continuous_possession=not len(loss),
        no_fall=not bool(prefix_physical[:, 8].any()),
        no_pole_contact=not bool(prefix_physical[:, 7].any()),
        terminal_line=original["terminal_line"],
        terminal_lane=original["terminal_lane"],
        within_13_5s=original["within_13_5s"],
    )
    failures = [key for key, passed in conditions.items() if not passed]
    return dict(passed=not failures, failures=failures, poles=gates,
                joint_finish_s=joint, scoring_stop_s=stop,
                max_gap_m=float(gap.max()),
                first_loss_s=None if not len(loss) else float(prefix_time[loss[0]]))
