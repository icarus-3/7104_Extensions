"""Native Linux & WSL2 Mode A + Mode B closed-loop evaluator for Dribble to Target Zone and Shoot.

Author: Zhu Ruijie (MC65809)

Evaluates frozen single-network RouteStudent checkpoints (V3 Power-Stop or V2 Anchor;
100% native 25-degree onboard camera with 50x79 multi-scale history, zero privileged
ground truth at inference) on the unmodified upstream q1_soccer.xml / Q1.yaml plant:
  - original : seeds 1890000..1890019 (20 formal episodes)
  - held     : seeds 1891000..1891019 (20 formal held-out episodes)
  - dev      : seeds 1892000..1892019 (20 development selection episodes)

Every episode is evaluated under both closed-loop post-goal protocols:
  - Mode A (0.42 s): standard post-goal uprightness & height check
  - Mode B (1.50 s): full native StudentControl closed-loop post-goal braking; counts as
    a full stationary stop only when the final 20 consecutive frames (0.40 s) satisfy
    uprightness > 0.88, height > 0.34 m, planar speed < 0.12 m/s, yaw rate < 0.25 rad/s,
    and mean joint angular velocity < 0.45 rad/s.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path
from statistics import median
from typing import Iterable

import numpy as np
import torch

from route_student import RouteStudent, StudentControl, load_route_student

MODULAR = Path(__file__).resolve().parents[2] / "dribble_target_zone_shoot_modular/src"
for _p in (MODULAR, MODULAR / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from q1_task.environment import MatchEnv  # noqa: E402
from q1_task.rules import Referee  # noqa: E402
from q1_task.shot_audit import confirmed_kick  # noqa: E402

ZONE_CENTER = np.array([5.5, 0.0], dtype=np.float64)
ZONE_HALF = np.array([0.35, 0.35], dtype=np.float64)
START_BALL_X = 4.5
OFFSET = 0.70
SECONDS = 14.0
MIN_ZONE_PROGRESS_M = 0.60
MAX_ZONE_ENTRY_SPEED_M_S = 1.00
POSE_GATE_RAD = 0.45
POST_GOAL_MODE_A_S = 0.42
POST_GOAL_MODE_B_S = 1.50
POST_RELEASE_MODE_B_S = 2.00

SPLITS = {
    "original": list(range(1890000, 1890020)),
    "held": list(range(1891000, 1891020)),
    "dev": list(range(1892000, 1892020)),
}


def sample_zone_layout(seed: int, start_x: float = START_BALL_X, offset: float = OFFSET) -> dict:
    rng = np.random.default_rng(seed)
    lateral = float(rng.uniform(-0.24, 0.24))
    heading = float(rng.uniform(-0.055, 0.055))
    ball_y_offset = float(rng.uniform(-0.10, 0.10))
    return {
        "cohort": "dribble_to_shot",
        "robot_xy": [start_x - offset, lateral],
        "ball_xy": [start_x, lateral + ball_y_offset],
        "yaw": heading,
        "ball_velocity_xy": [0.0, 0.0],
    }


def in_zone(xy: np.ndarray | list[float], center=ZONE_CENTER, half=ZONE_HALF) -> bool:
    return bool(np.all(np.abs(np.asarray(xy, dtype=np.float64) - center) <= half))


def front_goal(release: dict | None, entry_s: float | None, goal_standing_ok: bool) -> bool:
    return bool(
        goal_standing_ok
        and entry_s is not None
        and release is not None
        and release["contact_start_s"] >= entry_s
        and in_zone(release["contact_start_ball_xy_m"])
        and release["heading_error_rad"] < POSE_GATE_RAD
    )


class FrontalMatch(MatchEnv):
    """Unmodified MuJoCo MatchEnv with post-step frontal-entry and post-goal auditing."""

    def __init__(self, seed: int, seconds: float = SECONDS) -> None:
        super().__init__(seed, "dribble", seconds)

    def reset(self, seed: int, layout: dict | None = None):
        obs = super().reset(seed, layout)
        self._entered_zone = False
        self.controlled_entry_s: float | None = None
        self.zone_entry_speed_m_s: float | None = None
        self._contact_heading_rad = 0.0
        return obs

    def on_physics(self) -> None:
        p = self.player
        was_touching = self.touching
        ball = p.data.qpos[p.ball_addr:p.ball_addr + 2].copy()
        q = p.data.qpos[p.root_addr + 3:p.root_addr + 7]
        ryaw = math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))
        dyaw = math.atan2(-ball[1], 7.0 - ball[0]) - ryaw
        heading_err = abs(math.atan2(math.sin(dyaw), math.cos(dyaw)))
        n_before = len(self.physical_releases)
        super().on_physics()
        if not was_touching and self.touching:
            self._contact_heading_rad = heading_err
        if len(self.physical_releases) > n_before:
            self.physical_releases[-1]["heading_error_rad"] = self._contact_heading_rad
        if not self._entered_zone and in_zone(ball):
            self._entered_zone = True
            ball_speed = float(np.linalg.norm(p.data.qvel[p.ball_vel_addr:p.ball_vel_addr + 2]))
            if (
                self.first_touch is not None
                and (ball[0] - START_BALL_X) >= MIN_ZONE_PROGRESS_M
                and self.base.ball_distance() <= 0.85
                and ball_speed <= MAX_ZONE_ENTRY_SPEED_M_S
                and heading_err < POSE_GATE_RAD
            ):
                self.controlled_entry_s = float(p.data.time)
                self.zone_entry_speed_m_s = ball_speed

    def step(self, raw_action, after_goal: bool = False):
        if not after_goal:
            return super().step(raw_action)
        p = self.player
        self.base.action_source.action = np.asarray(raw_action, dtype=np.float32)
        for _ in range(p.decimation):
            p.step(auto_reset=False, on_physics=self.on_physics)
        v = p.model.jnt_dofadr[p.root_joint]
        finite = np.isfinite(p.data.qpos).all() and np.isfinite(p.data.qvel).all()
        fall = (
            not finite
            or p.data.qpos[p.root_addr + 2] < p.cfg["rewards"]["terminate_height"]
            or np.square(p.data.qvel[v:v + 6]).sum() > p.cfg["rewards"]["terminate_vel"]
        )
        cause = "fall" if fall else "goal"
        obs = p.prepare_observation() if finite else np.zeros(79, dtype=np.float32)
        return obs, cause


def reset_student_episode(env: FrontalMatch, seed: int, offset: float = OFFSET):
    env.player.rng = np.random.default_rng(seed)
    lay = sample_zone_layout(seed, START_BALL_X, offset)
    obs = env.reset(seed, lay)
    return obs, lay


def run_mode_a(env: FrontalMatch, actor: RouteStudent, seed: int, max_seconds: float = SECONDS) -> dict:
    env.seconds = max_seconds
    obs, lay = reset_student_episode(env, seed, OFFSET)
    controller = StudentControl(actor)
    p = env.player
    goal_time = None
    cause = None
    while True:
        obs, cause = env.step(controller.action(obs), after_goal=goal_time is not None)
        now = float(p.data.time)
        if cause == "goal" and goal_time is None:
            goal_time = now
        if cause == "goal" and now - goal_time + 1e-9 < POST_GOAL_MODE_A_S:
            continue
        if cause:
            break

    upright = -float(obs[2])
    height = float(p.data.qpos[p.root_addr + 2])
    fell = cause == "fall"
    standing_after_goal = bool(cause == "goal" and upright > 0.85 and height > 0.34)
    kicks = [r for r in env.physical_releases if confirmed_kick(r)]
    any_zone_kicks = [r for r in kicks if in_zone(r["contact_start_ball_xy_m"])]
    post_zone_kicks = [
        r for r in any_zone_kicks
        if env.controlled_entry_s is not None
        and r["contact_start_s"] >= env.controlled_entry_s
    ]
    last_kick = kicks[-1] if kicks else None
    geom_zone_goal = bool(
        goal_time is not None
        and not fell
        and env.controlled_entry_s is not None
        and last_kick is not None
        and last_kick["contact_start_s"] >= env.controlled_entry_s
        and in_zone(last_kick["contact_start_ball_xy_m"])
    )
    frontal_zone_goal = front_goal(last_kick, env.controlled_entry_s, standing_after_goal)
    x5_kicks = [r for r in kicks if r["contact_start_ball_xy_m"][0] >= 5.0]
    first_in_zone_heading_deg = (
        round(math.degrees(any_zone_kicks[0]["heading_error_rad"]), 3) if any_zone_kicks else None
    )
    return {
        "seed": int(seed),
        "layout": lay,
        "delay_frames": int(p.ball_delay),
        "first_event": env.referee.event,
        "termination": cause,
        "controlled_entry": env.controlled_entry_s is not None,
        "entry_time_s": round(env.controlled_entry_s, 4) if env.controlled_entry_s is not None else None,
        "entry_speed_m_s": round(env.zone_entry_speed_m_s, 4) if env.zone_entry_speed_m_s is not None else None,
        "in_zone_kick": len(post_zone_kicks) > 0,
        "first_zone_heading_deg": first_in_zone_heading_deg,
        "legal_goal": goal_time is not None,
        "goal_time_s": round(goal_time, 4) if goal_time is not None else None,
        "geom_zone_goal": geom_zone_goal,
        "frontal_zone_goal": frontal_zone_goal,
        "fell": fell,
        "post_goal_stand_ok": standing_after_goal,
        "heading_err_deg": round(math.degrees(last_kick["heading_error_rad"]), 3) if (frontal_zone_goal and last_kick) else None,
        "first_x5_speed_m_s": round(x5_kicks[0]["goalward_speed"], 4) if x5_kicks else None,
        "last_x5_speed_m_s": round(x5_kicks[-1]["goalward_speed"], 4) if x5_kicks else None,
        "scoring_kick_speed_m_s": round(last_kick["goalward_speed"], 4) if (frontal_zone_goal and last_kick) else None,
        "last_kick": {
            "start_s": round(last_kick["contact_start_s"], 4),
            "start_xy": [round(float(v), 5) for v in last_kick["contact_start_ball_xy_m"]],
            "goalward_speed_m_s": round(float(last_kick["goalward_speed"]), 5),
            "heading_err_rad": round(float(last_kick["heading_error_rad"]), 6),
        } if last_kick else None,
    }


def run_mode_b(env: FrontalMatch, actor: RouteStudent, seed: int, max_seconds: float = SECONDS) -> dict:
    env.seconds = max_seconds
    obs, _ = reset_student_episode(env, seed, OFFSET)
    controller = StudentControl(actor)
    p = env.player
    root_dof = p.model.jnt_dofadr[p.root_joint]
    joint_dofs = np.unique(p.model.jnt_dofadr[p.model.actuator_trnid[:, 0]])
    goal_time = None
    release_time = None
    stop_time = None
    stopped_frames = 0
    trace = []
    cause = None
    while True:
        obs, cause = env.step(controller.action(obs), after_goal=goal_time is not None)
        now = float(p.data.time)
        if cause == "goal" and goal_time is None:
            goal_time = now
        if release_time is None and env.controlled_entry_s is not None:
            release_time = next(
                (
                    r["time_s"] for r in env.physical_releases
                    if confirmed_kick(r) and front_goal(r, env.controlled_entry_s, True)
                ),
                None,
            )
        qvel = p.data.qvel
        planar_speed = float(np.linalg.norm(qvel[root_dof:root_dof + 2]))
        yaw_rate = abs(float(qvel[root_dof + 5]))
        joint_speed = float(np.abs(qvel[joint_dofs]).mean())
        upright = -float(obs[2])
        height = float(p.data.qpos[p.root_addr + 2])
        if release_time is not None:
            still = (
                upright > 0.88
                and height > 0.34
                and planar_speed < 0.12
                and yaw_rate < 0.25
                and joint_speed < 0.45
            )
            stopped_frames = stopped_frames + 1 if still else 0
            if stopped_frames >= 20 and stop_time is None:
                stop_time = now - release_time
            trace.append((now, planar_speed, yaw_rate, joint_speed, upright, height, stopped_frames))
            env.seconds = max(max_seconds, release_time + POST_RELEASE_MODE_B_S)
        if cause == "goal" and now - goal_time + 1e-9 < POST_GOAL_MODE_B_S:
            continue
        if cause:
            break

    endpoint = (
        goal_time + POST_GOAL_MODE_B_S if goal_time is not None
        else (release_time + POST_RELEASE_MODE_B_S if release_time is not None else None)
    )
    sample = next((f for f in trace if f[0] + 1e-8 >= endpoint), None) if endpoint is not None else None
    extended_fell = cause == "fall"
    post_release_fell = bool(extended_fell and release_time is not None)
    stopped = bool(sample is not None and sample[6] >= 20 and not extended_fell)
    return {
        "mode_b_termination": cause,
        "extended_fell": extended_fell,
        "post_release_fell": post_release_fell,
        "release_time_s": round(release_time, 4) if release_time is not None else None,
        "stopped": stopped,
        "stopped_frames": int(stopped_frames),
        "stop_time_s": round(stop_time, 4) if stop_time is not None else None,
        "final_planar_speed_m_s": round(sample[1], 5) if sample is not None else None,
        "final_joint_speed_rad_s": round(trace[-1][3], 5) if trace else None,
    }


_W_ACTOR: RouteStudent | None = None
_W_ENVA: FrontalMatch | None = None
_W_ENVB: FrontalMatch | None = None
_W_MAX_S: float = SECONDS


def _worker_init(ckpt_path: str, max_seconds: float) -> None:
    global _W_ACTOR, _W_ENVA, _W_ENVB, _W_MAX_S
    torch.set_num_threads(1)
    _W_ACTOR, _ = load_route_student(ckpt_path, device="cpu")
    _W_ENVA = FrontalMatch(1890000, max_seconds)
    _W_ENVB = FrontalMatch(1890000, max_seconds)
    _W_MAX_S = max_seconds


def _eval_one_seed(seed: int) -> dict:
    a = run_mode_a(_W_ENVA, _W_ACTOR, seed, _W_MAX_S)
    b = run_mode_b(_W_ENVB, _W_ACTOR, seed, _W_MAX_S)
    assert a["legal_goal"] == (b["mode_b_termination"] == "goal" or (b["extended_fell"] and a["goal_time_s"] is not None))
    return {**a, **b}


def summarize_episodes(episodes: list[dict]) -> dict:
    goals = [e for e in episodes if e["frontal_zone_goal"]]
    first_heads = [e["first_zone_heading_deg"] for e in episodes if e["first_zone_heading_deg"] is not None]
    goal_heads = [e["heading_err_deg"] for e in goals if e["heading_err_deg"] is not None]
    fspds = [e["first_x5_speed_m_s"] for e in episodes if e["first_x5_speed_m_s"] is not None]
    lspds = [e["last_x5_speed_m_s"] for e in episodes if e["last_x5_speed_m_s"] is not None]
    score_spds = [e["scoring_kick_speed_m_s"] for e in goals if e["scoring_kick_speed_m_s"] is not None]
    end_spds = [e["final_planar_speed_m_s"] for e in goals if e["final_planar_speed_m_s"] is not None]
    stop_ts = [e["stop_time_s"] for e in goals if e["stopped"] and e["stop_time_s"] is not None]
    stopped_goals = sum(e["stopped"] for e in goals)
    return {
        "episodes_count": len(episodes),
        "controlled_entries": sum(e["controlled_entry"] for e in episodes),
        "in_zone_kicks": sum(e["in_zone_kick"] for e in episodes),
        "legal_goals": sum(e["legal_goal"] for e in episodes),
        "geom_zone_goals": sum(e["geom_zone_goal"] for e in episodes),
        "frontal_zone_goals": len(goals),
        "falls": sum(e["fell"] for e in episodes),
        "extended_falls": sum(e["extended_fell"] for e in episodes),
        "post_release_falls": sum(e["post_release_fell"] for e in episodes),
        "stopped_goals": stopped_goals,
        "stopped_rate": round(stopped_goals / len(goals), 4) if goals else None,
        "median_first_zone_heading_deg": round(float(median(first_heads)), 3) if first_heads else None,
        "median_frontal_heading_deg": round(float(median(goal_heads)), 3) if goal_heads else None,
        "median_first_x5_speed_m_s": round(float(median(fspds)), 3) if fspds else None,
        "median_last_x5_speed_m_s": round(float(median(lspds)), 3) if lspds else None,
        "peak_x5_speed_m_s": round(float(max(lspds)), 3) if lspds else None,
        "median_scoring_speed_m_s": round(float(median(score_spds)), 3) if score_spds else None,
        "median_mode_b_final_speed_m_s": round(float(median(end_spds)), 4) if end_spds else None,
        "median_stop_time_s": round(float(median(stop_ts)), 3) if stop_ts else None,
        "episodes": episodes,
    }


def evaluate_splits(ckpt_path: Path, split_names: Iterable[str], workers: int = 1, max_seconds: float = SECONDS) -> dict:
    _, meta = load_route_student(ckpt_path, device="cpu")
    meta["checkpoint"] = ckpt_path.name
    report = {
        "checkpoint_meta": meta,
        "protocol": "native-frontal-dual-mode-v3",
        "referee": Referee.profile,
        "splits": {},
    }
    if workers > 1:
        with mp.get_context("fork").Pool(workers, initializer=_worker_init, initargs=(str(ckpt_path), max_seconds)) as pool:
            for name in split_names:
                eps = pool.map(_eval_one_seed, SPLITS[name], chunksize=1)
                report["splits"][name] = summarize_episodes(eps)
    else:
        _worker_init(str(ckpt_path), max_seconds)
        for name in split_names:
            eps = [_eval_one_seed(s) for s in SPLITS[name]]
            report["splits"][name] = summarize_episodes(eps)
    return report


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    default_ckpt = repo_root / "experiments/dribble_target_zone_shoot_gpu_rl/checkpoints/zone_shoot_student_v3_power_stop.pt"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", type=Path, default=MODULAR, help="Optional course checkout (unused when bundled assets are present)")
    ap.add_argument("--checkpoint", "--ckpt", type=Path, default=default_ckpt)
    ap.add_argument("--split", choices=("original", "held", "dev", "formal40", "all60"), default="formal40")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--output", "--out", type=Path, default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    chosen = (
        ["original", "held"] if args.split == "formal40"
        else (["original", "held", "dev"] if args.split == "all60" else [args.split])
    )
    report = evaluate_splits(args.checkpoint.resolve(), chosen, workers=max(1, args.workers))
    for name in chosen:
        res = report["splits"][name]
        print(
            f"[{name:8s}] entries={res['controlled_entries']:2d}/{res['episodes_count']} "
            f"legal_goals={res['legal_goals']:2d}/{res['episodes_count']} "
            f"frontal_zone_goals={res['frontal_zone_goals']:2d}/{res['episodes_count']} "
            f"falls(A/B)={res['falls']}/{res['extended_falls']} "
            f"mode_b_stop={res['stopped_goals']:2d}/{res['frontal_zone_goals']} "
            f"med_end_v={res['median_mode_b_final_speed_m_s']}m/s "
            f"med_score_v={res['median_scoring_speed_m_s']}m/s",
            flush=True,
        )
    if len(chosen) > 1:
        pooled = sum((report["splits"][n]["episodes"] for n in chosen), [])
        tot = summarize_episodes(pooled)
        print(
            f"[{args.split:8s}] entries={tot['controlled_entries']:2d}/{tot['episodes_count']} "
            f"legal_goals={tot['legal_goals']:2d}/{tot['episodes_count']} "
            f"frontal_zone_goals={tot['frontal_zone_goals']:2d}/{tot['episodes_count']} "
            f"falls(A/B)={tot['falls']}/{tot['extended_falls']} "
            f"mode_b_stop={tot['stopped_goals']:2d}/{tot['frontal_zone_goals']} "
            f"med_end_v={tot['median_mode_b_final_speed_m_s']}m/s "
            f"med_score_v={tot['median_scoring_speed_m_s']}m/s",
            flush=True,
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved evaluation report to {args.output}")


if __name__ == "__main__":
    main()
