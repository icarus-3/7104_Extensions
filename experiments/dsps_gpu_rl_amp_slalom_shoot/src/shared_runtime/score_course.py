"""Independent referee for one continuous Q1 dribble through the nominal course."""
import argparse
import json
from pathlib import Path

import numpy as np


GATES = np.array([[-2., 2.418], [.024, 2.546], [1.839, 2.517]])
ORIGIN = np.array([-3.1899763, 2.40265009])
END = np.array([2.9224544, 2.48574656])
CONTROL_RADIUS = .45
END_HALF_WIDTH = .50
TIME_LIMIT = 13.5
HOLD = 1.
DT = .002
TOL = 1.e-8


def crossing(t, xy, plane):
    at = np.flatnonzero((xy[:-1, 0] < plane) & (xy[1:, 0] >= plane))
    if not len(at):
        return None, None
    i = at[0]
    ratio = (plane - xy[i, 0]) / (xy[i + 1, 0] - xy[i, 0])
    return float(t[i] + ratio * (t[i + 1] - t[i])), float(xy[i, 1] + ratio * (xy[i + 1, 1] - xy[i, 1]))


def has_recovered(support):
    # The frozen single-bend judge latches the flight event. A brief contact
    # interruption restarts the 100 ms support timer but preserves the latch.
    for column in support.T:
        airborne = landed = 0
        armed = False
        for touch in column:
            if touch:
                airborne = 0
                if armed:
                    landed += 1
                    if landed >= 50:
                        return True
            else:
                landed = 0
                airborne += 1
                if airborne >= 20:
                    armed = True
    return False


def touches(physical, dt=DT):
    active = np.flatnonzero(physical[:, 5])
    if not len(active):
        return []
    groups = np.split(active, np.flatnonzero(np.diff(active) > 50) + 1)
    out = []
    previous_end = None
    for group in groups:
        start, end = int(group[0]), int(group[-1])
        travel = None if previous_end is None else float(np.linalg.norm(
            np.diff(physical[previous_end+1:start+1, 1:3], axis=0), axis=1).sum())
        out.append(dict(time_s=float(physical[start, 0]), released_s=float(physical[end, 0] + DT),
                        xy=physical[start, 1:3].tolist(), foot_mask=int(physical[start, 5]),
                        contributing_feet=int(np.bitwise_or.reduce(physical[group, 5].astype(int))),
                        incoming_m_s=float(np.linalg.norm(physical[start, 3:5])), free_roll_m=travel,
                        recovered=has_recovered(physical[start:start + int(1.05 / dt), 9:11])))
        previous_end = end
    return out


def gate_result(t, root, ball, pole, sign, events):
    px, py = pole
    actors = {}
    for name, pos in (("robot", root), ("ball", ball)):
        when, y = crossing(t, pos, px)
        lateral = None if y is None else float(sign * (y - py))
        actors[name] = dict(cross_s=when, signed_clearance_m=lateral,
                            passed=lateral is not None and .23 - TOL <= lateral <= .85 + TOL)
    arc = [item for item in events if px - .38 <= item['xy'][0] <= px + .40
           and .16 <= sign * (item['xy'][1] - py) <= .90
           and item['free_roll_m'] is not None and item['incoming_m_s'] >= .04]
    chain = [e for e in arc if .15 <= e['free_roll_m'] <= .25 and e['recovered']]
    return dict(actors, side='left' if sign > 0 else 'right', certified_retouch_s=[e['time_s'] for e in chain],
                moving_retouches=arc, passed=bool(chain and all(a['passed'] for a in actors.values())))


def expect(condition, message):
    if not condition:
        raise ValueError(message)


def score_course(trace):
    if isinstance(trace, (Path, str)):
        with np.load(trace, allow_pickle=False) as data:
            return score_course(data)
    n = int(np.asarray(trace['n_poles']).item())
    p = np.asarray(trace['physical'], dtype=float)
    s = np.asarray(trace['samples'], dtype=float)
    route = np.asarray(trace['route_xy'], dtype=float)
    poles = np.asarray(trace['poles_xy'], dtype=float)
    frame = int(np.asarray(trace['reference_start_frame']).item())
    expect(n in (2, 3), 'Only the two-pole prefix and three-pole nominal course are defined')
    expect(poles.ndim == 2 and poles.shape[0] >= n and np.allclose(poles[:n], GATES[:n], rtol=0, atol=.0001), 'Unexpected course layout')
    expect(route.shape == (676, 2) and np.allclose(route[[0, -1]], [ORIGIN, END], atol=.0001, rtol=0), 'Provide the complete unpadded nominal route in field coordinates')
    expect(p.ndim == 2 and p.shape[1] == 15 and len(p) > 0 and np.isfinite(p).all(), 'Invalid physics trace')
    expect(s.ndim == 2 and s.shape[1] >= 12 and np.isfinite(s).all(), 'Invalid control samples')
    expect(len(p) == (len(s) - 1) * 10 and abs(p[0, 0]) < TOL and np.allclose(np.diff(p[:, 0]), DT, rtol=0, atol=TOL), 'Missing, duplicated or discontinuous physics steps')
    expect(abs(s[0, 0]) < TOL and np.allclose(np.diff(s[:, 0]), .02, rtol=0, atol=TOL), 'Missing, duplicated or discontinuous control ticks')
    expect(np.allclose(s[:-1, 1:5], p[::10][:, [13, 14, 1, 2]], atol=1.e-6, rtol=0), 'Control and physics poses differ')
    t = np.r_[p[:, 0], s[-1, 0]]
    robot = np.vstack((p[:, 13:15], s[-1, 1:3]))
    ball = np.vstack((p[:, 1:3], s[-1, 3:5]))
    finish = route[-1] if n == 3 else np.array([GATES[1, 0] + .40, np.interp(GATES[1, 0] + .40, route[:, 0], route[:, 1])])
    ends = {}
    for name, pos in (('robot', robot), ('ball', ball)):
        when, y = crossing(t, pos, finish[0]); ends[name] = dict(cross_s=when, y_m=y)
    times = [result['cross_s'] for result in ends.values()]
    joint = None if None in times else max(times)
    stop = t[-1] if joint is None else min(t[-1], joint + HOLD)
    # Include the final state of a contact straddling the endpoint, without using
    # any contacts or recovery steps that occurred after the retention period.
    end_index = min(len(t)-1, int(np.searchsorted(t, stop - TOL)))
    valid = slice(0, end_index + 1)
    ph = p[:end_index]
    events = touches(ph, float(np.median(np.diff(t))))
    gates = [gate_result(t[valid], robot[valid], ball[valid], pole, 1 if i % 2 == 0 else -1, events) for i, pole in enumerate(GATES[:n])]
    gap = np.linalg.norm(robot - ball, axis=1)
    hold = 0.
    if joint is not None:
        after = t >= joint - TOL
        remains = ((gap <= CONTROL_RADIUS + TOL) & (robot[:, 0] >= finish[0] - TOL) & (ball[:, 0] >= finish[0] - TOL)
                   & (np.abs(robot[:, 1] - finish[1]) <= END_HALF_WIDTH + TOL) & (np.abs(ball[:, 1] - finish[1]) <= END_HALF_WIDTH + TOL))
        violations = np.flatnonzero(after & ~remains)
        hold = max(0., float((t[violations[0]] if len(violations) else t[-1]) - joint))
    # The README's nominal robot-only test compares post-control-step poses at
    # matching reference frames, using component-wise RMSE and a final 2-D norm.
    available = min(len(s) - 1, len(route) - 1)
    rmse = float(np.sqrt(np.mean((s[1:available + 1, 1:3] - route[1:available + 1]) ** 2)))
    full_clock = available == len(route) - 1
    endpoint_error = float(np.linalg.norm(s[available, 1:3] - END)) if full_clock else None
    official_ph = p[:available * 10]
    official = dict(last_reference_frame=full_clock, endpoint_error_m=endpoint_error, root_xy_rmse_m=rmse,
                    physical_no_fall_or_pole=not bool(official_ph[:, 7:9].any()))
    official['nominal_alignment_passed'] = bool(full_clock and frame == 0 and endpoint_error <= .5 + TOL and rmse <= .5 + TOL and official['physical_no_fall_or_pole'])
    conditions = dict(course_start=(frame == 0 and np.linalg.norm(robot[0] - ORIGIN) < .001),
                      clean_ball_start=(int(p[0, 5]) == 0 and int(p[0, 6]) == 0 and np.linalg.norm(p[0, 3:5]) <= 1.e-7),
                      gates_and_touch_chains=all(row['passed'] for row in gates),
                      continuous_possession=bool(np.max(gap[valid]) <= CONTROL_RADIUS + TOL),
                      no_fall=not bool(ph[:, 8].any()), no_pole_contact=not bool(ph[:, 7].any()),
                      feet_only=not bool(ph[:, 6].any()), terminal_line=joint is not None,
                      terminal_lane=all(row['y_m'] is not None and abs(row['y_m'] - finish[1]) <= END_HALF_WIDTH + TOL for row in ends.values()),
                      within_13_5s=joint is not None and joint <= TIME_LIMIT + TOL,
                      hold_1s=hold >= HOLD - TOL)
    if n == 3:
        conditions['official_nominal_alignment'] = official['nominal_alignment_passed']
    conditions = {key: bool(value) for key, value in conditions.items()}
    loss = np.flatnonzero(gap[valid] > CONTROL_RADIUS + TOL)
    return dict(passed=all(conditions.values()), conditions=conditions, failures=[k for k,v in conditions.items() if not v],
                poles=gates, n_poles=n, finish_xy=finish.tolist(), finish=ends, joint_finish_s=joint,
                hold_s=hold, end_time_s=float(t[-1]), max_gap_m=float(np.max(gap[valid])),
                first_loss_s=float(t[loss[0]]) if len(loss) else None, official_nominal=official, touches=events)


def score_two_gate_prefix(trace):
    """Apply the original two-gate endpoint and corridor to a continuous recording."""
    if isinstance(trace, (Path, str)):
        with np.load(trace, allow_pickle=False) as data:
            return score_two_gate_prefix(data)
    prefix = {k: trace[k] for k in ('physical','samples','route_xy','poles_xy','reference_start_frame')}
    prefix['n_poles'] = np.array(2)
    return score_course(prefix)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--out', type=Path)
    args=parser.parse_args()
    result=json.dumps(score_course(args.trace), indent=2, allow_nan=False)+'\n'
    if args.out:
        args.out.write_text(result)
    else:
        print(result, end='')


if __name__ == '__main__':
    main()
