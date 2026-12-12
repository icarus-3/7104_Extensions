"""Standalone Linux & WSL2 closed-loop evaluator for the Dribble to Target Zone and Shoot student (V3 Power-Stop / V2).

Author: Zhu Ruijie (MC65809)

Evaluates the frozen single-network RouteStudent (100% native 25-degree onboard camera,
zero privileged ground truth at inference) on the paired target-zone shooting benchmark:
  - original : seeds 1890000..1890019 (20 formal episodes)
  - held     : seeds 1891000..1891019 (20 formal held-out episodes)
  - dev      : seeds 1892000..1892019 (20 development selection episodes)

Uses the bundled course runtime by default. The fixed delay reproduces the public
standalone reset protocol. This is distinct from the historical training harness.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import median
from typing import Iterable

import mujoco
import numpy as np
import torch
import torch.nn as nn

from route_student import load_route_student
MODULAR = Path(__file__).resolve().parents[2] / "dribble_target_zone_shoot_modular/src"
sys.path.insert(0, str(MODULAR))
from q1_task.rules import Referee

ZONE_CENTER = (5.5, 0.0)
ZONE_HALF = (0.35, 0.35)
START_BALL_X = 4.5
MIN_ZONE_PROGRESS_M = 0.60
MIN_CONTROL_SECONDS = 0.20
POSE_GATE_RAD = 0.45
POST_GOAL_HOLD_S = 0.42
DT = 0.02

SPLITS = {
    "original": list(range(1890000, 1890020)),
    "held": list(range(1891000, 1891020)),
    "dev": list(range(1892000, 1892020)),
}


def sample_zone_layout(seed: int, start_x: float = START_BALL_X) -> dict:
    rng = np.random.default_rng(seed)
    lateral = float(rng.uniform(-0.24, 0.24))
    heading = float(rng.uniform(-0.055, 0.055))
    offset = float(rng.uniform(-0.10, 0.10))
    return {
        "robot_xy": [start_x - 0.70, lateral],
        "ball_xy": [start_x, lateral + offset],
        "yaw": heading,
    }


def in_zone(xy: np.ndarray | list[float], center=ZONE_CENTER, half=ZONE_HALF) -> bool:
    return abs(float(xy[0]) - center[0]) <= half[0] and abs(float(xy[1]) - center[1]) <= half[1]


class _SuppliedAction(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.action = np.zeros(22, dtype=np.float32)

    def forward(self, obs, history):
        return torch.from_numpy(self.action[None])


def build_player(upstream_root: Path):
    for rel in ("vendor", "shared/supermimic", "shared/q1-mujoco", "3rdparty/SuperMimic/src"):
        p = str(upstream_root / rel)
        if p not in sys.path:
            sys.path.insert(0, p)

    from expert.control import BoundedSoccerPlayer
    from expert.runtime import SoccerPlayer

    class SteppedZonePlayer(BoundedSoccerPlayer):
        def observation(self):
            return self._prepared_obs.copy()

        def _q1_episode_end(self):
            return None

        def prepare_observation(self):
            self._prepared_obs = SoccerPlayer.observation(self)
            return self._prepared_obs.copy()

    dummy_policy = _SuppliedAction()
    # Reference checkpoint path is only passed to satisfy BoundedSoccerPlayer.__init__ config loading;
    # policy execution uses dummy_policy driven exclusively by RouteStudent.
    ref_cfg_ckpt = upstream_root / "shared/supermimic/expert/checkpoints/model_17800.pth"
    player = SteppedZonePlayer(str(ref_cfg_ckpt), seed=1890000, reset_mode="default", policy=dummy_policy)
    return player


def evaluate_seeds(player, student, seeds: Iterable[int], max_seconds: float = 14.0) -> dict:
    foot_bodies = {player.model.body(n).id for n in player.cfg["asset"]["foot_names"]}
    foot_geoms = {
        i for i in range(player.model.ngeom)
        if player.model.geom_bodyid[i] in foot_bodies and player.model.geom_contype[i]
    }
    ball_geom = player.model.geom("soccer_ball").id

    episodes = []
    for seed in seeds:
        player.rng = np.random.default_rng(seed)
        # Public standalone protocol: keep the delay sampled at construction with
        # seed 1890000 and draw visibility/noise from a new per-seed stream.
        mujoco.mj_resetData(player.model, player.data)
        lay = sample_zone_layout(seed)
        yaw = lay["yaw"]
        player.data.qpos[player.root_addr:player.root_addr + 7] = [
            *lay["robot_xy"], player.cfg["init_state"]["pos"][2],
            math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0),
        ]
        player.data.qpos[player.pos_addrs] = player.default_pos
        player.data.qpos[player.ball_addr:player.ball_addr + 7] = [*lay["ball_xy"], 0.11, 1.0, 0.0, 0.0, 0.0]
        player.data.qvel[:] = 0.0
        player.data.ctrl[:] = 0.0
        player.actions[:] = 0.0
        player.targets[:] = player.default_pos
        player.history[:] = 0.0
        player.ball_history[:] = 0.0
        player.physics_steps = player.control_steps = player.total_steps = player.goal_hold_steps = 0
        mujoco.mj_forward(player.model, player.data)

        referee = Referee(player.model, player.data)
        referee.reset(player.data.qpos[player.ball_addr:player.ball_addr + 3])
        first_touch = None
        best_control_s = 0.0
        touching = False
        controlled_s = 0.0
        first_entry = None
        prev_bvel = np.zeros(2, dtype=np.float64)
        seg = None
        releases = []
        goal_time = None
        fell = False
        stand_ok = False

        obs = player.prepare_observation()
        history = np.repeat(obs[None], 50, axis=0)

        def on_physics():
            nonlocal first_touch, touching, controlled_s, best_control_s, prev_bvel, seg, goal_time
            ball = player.data.qpos[player.ball_addr:player.ball_addr + 3]
            if goal_time is None and referee.update(player.data, ball) == "goal":
                goal_time = float(player.data.time)
            t_now = False
            imp = 0.0
            for cid, c in enumerate(player.data.contact):
                if c.dist > 0.0 or c.efc_address < 0 or ball_geom not in c.geom:
                    continue
                other = int(c.geom[0] if c.geom[1] == ball_geom else c.geom[1])
                if other in foot_geoms:
                    t_now = True
                    f = np.zeros(6, dtype=np.float64)
                    mujoco.mj_contactForce(player.model, player.data, cid, f)
                    imp += float(np.linalg.norm(f[:3])) * player.model.opt.timestep
            if t_now:
                if not touching:
                    q = player.data.qpos[player.root_addr + 3:player.root_addr + 7]
                    ryaw = math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))
                    dyaw = math.atan2(-ball[1], 7.0 - ball[0]) - ryaw
                    herr = abs(math.atan2(math.sin(dyaw), math.cos(dyaw)))
                    seg = dict(
                        start_s=float(player.data.time),
                        start_xy=ball[:2].copy(),
                        imp=0.0,
                        before_v=prev_bvel.copy(),
                        herr=herr,
                    )
                seg["imp"] += imp
                if first_touch is None:
                    first_touch = float(player.data.time)
            if touching and not t_now and seg is not None:
                v = player.data.qvel[player.ball_vel_addr:player.ball_vel_addr + 2].copy()
                d = np.array([7.0, 0.0]) - ball[:2]
                d /= max(float(np.linalg.norm(d)), 1e-9)
                gspd = float(d @ v)
                ggain = float(d @ (v - seg["before_v"]))
                if seg["imp"] >= 0.01 and ggain >= 0.05 and gspd > 0.20:
                    releases.append(dict(
                        start_s=seg["start_s"],
                        start_xy=seg["start_xy"].tolist(),
                        goalward_speed_m_s=gspd,
                        heading_err_rad=seg["herr"],
                    ))
                seg = None
            touching = t_now
            q = player.data.qpos[player.root_addr + 3:player.root_addr + 7]
            upr = (1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2)) > 0.65
            bdist = float(np.linalg.norm(ball[:2] - player.data.qpos[player.root_addr:player.root_addr + 2]))
            bspd = float(np.linalg.norm(player.data.qvel[player.ball_vel_addr:player.ball_vel_addr + 2]))
            if first_touch is not None and bdist < 0.80 and bspd < 1.50 and upr:
                controlled_s += float(player.model.opt.timestep)
                best_control_s = max(best_control_s, controlled_s)
            else:
                controlled_s = 0.0
            prev_bvel = player.data.qvel[player.ball_vel_addr:player.ball_vel_addr + 2].copy()

        max_steps = int(math.ceil((max_seconds + POST_GOAL_HOLD_S + 0.5) / DT))
        for _ in range(max_steps):
            action = student.act_numpy(history)
            player.policy.action = action
            for _ in range(player.decimation):
                player.step(auto_reset=False, on_physics=on_physics)
            ball2 = player.data.qpos[player.ball_addr:player.ball_addr + 2]
            bdist = float(np.linalg.norm(ball2 - player.data.qpos[player.root_addr:player.root_addr + 2]))
            if (
                first_entry is None
                and first_touch is not None
                and best_control_s >= MIN_CONTROL_SECONDS
                and (ball2[0] - START_BALL_X) >= MIN_ZONE_PROGRESS_M
                and bdist <= 0.85
                and in_zone(ball2)
            ):
                first_entry = float(player.data.time)
            if player.data.qpos[player.root_addr + 2] < player.cfg["rewards"]["terminate_height"]:
                fell = True
                break
            if referee.event and referee.event != "goal":
                break
            if goal_time is not None and float(player.data.time) >= goal_time + POST_GOAL_HOLD_S:
                stand_ok = True
                break
            if goal_time is None and float(player.data.time) >= max_seconds:
                break
            obs = player.prepare_observation()
            history = np.concatenate((obs[None], history[:-1]), axis=0)

        post_zone_kicks = [
            r for r in releases
            if first_entry is not None and r["start_s"] >= first_entry and in_zone(r["start_xy"])
        ]
        last_kick = releases[-1] if releases else None
        geom_zone_goal = bool(
            goal_time is not None
            and not fell
            and first_entry is not None
            and last_kick is not None
            and last_kick["start_s"] >= first_entry
            and in_zone(last_kick["start_xy"])
        )
        frontal_zone_goal = bool(
            geom_zone_goal and last_kick["heading_err_rad"] < POSE_GATE_RAD and stand_ok
        )
        x5 = [r for r in releases if r["start_xy"][0] >= 5.0]
        episodes.append({
            "seed": int(seed),
            "layout": lay,
            "delay_frames": int(player.ball_delay),
            "first_event": referee.event,
            "max_continuous_control_s": round(best_control_s, 3),
            "first_zone_heading_deg": round(math.degrees(post_zone_kicks[0]["heading_err_rad"]), 2) if post_zone_kicks else None,
            "last_kick": last_kick,
            "controlled_entry": first_entry is not None,
            "entry_time_s": round(first_entry, 3) if first_entry is not None else None,
            "in_zone_kick": len(post_zone_kicks) > 0,
            "legal_goal": goal_time is not None,
            "goal_time_s": round(goal_time, 3) if goal_time is not None else None,
            "geom_zone_goal": geom_zone_goal,
            "frontal_zone_goal": frontal_zone_goal,
            "fell": fell,
            "post_goal_stand_ok": stand_ok,
            "heading_err_deg": round(math.degrees(last_kick["heading_err_rad"]), 2) if (frontal_zone_goal and last_kick) else None,
            "first_x5_speed_m_s": round(x5[0]["goalward_speed_m_s"], 3) if x5 else None,
            "last_x5_speed_m_s": round(x5[-1]["goalward_speed_m_s"], 3) if x5 else None,
        })

    heads = [e["heading_err_deg"] for e in episodes if e["heading_err_deg"] is not None]
    fspds = [e["first_x5_speed_m_s"] for e in episodes if e["first_x5_speed_m_s"] is not None]
    lspds = [e["last_x5_speed_m_s"] for e in episodes if e["last_x5_speed_m_s"] is not None]
    return {
        "episodes_count": len(episodes),
        "controlled_entries": sum(e["controlled_entry"] for e in episodes),
        "in_zone_kicks": sum(e["in_zone_kick"] for e in episodes),
        "legal_goals": sum(e["legal_goal"] for e in episodes),
        "geom_zone_goals": sum(e["geom_zone_goal"] for e in episodes),
        "frontal_zone_goals": sum(e["frontal_zone_goal"] for e in episodes),
        "falls": sum(e["fell"] for e in episodes),
        "median_frontal_heading_deg": round(float(median(heads)), 2) if heads else None,
        "median_first_x5_speed_m_s": round(float(median(fspds)), 3) if fspds else None,
        "median_last_x5_speed_m_s": round(float(median(lspds)), 3) if lspds else None,
        "episodes": episodes,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    default_ckpt = repo_root / "experiments/dribble_target_zone_shoot_gpu_rl/checkpoints/zone_shoot_student_v3_power_stop.pt"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", type=Path, default=MODULAR, help="Optional course checkout")
    ap.add_argument("--checkpoint", "--ckpt", type=Path, default=default_ckpt)
    ap.add_argument("--split", choices=("original", "held", "dev", "formal40", "all60"), default="formal40")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--output", "--out", type=Path, default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    student, meta = load_route_student(args.checkpoint, device="cpu")
    player = build_player(args.upstream.resolve())

    chosen = ["original", "held"] if args.split == "formal40" else (
        ["original", "held", "dev"] if args.split == "all60" else [args.split]
    )
    meta["checkpoint"] = args.checkpoint.name
    report = {"checkpoint_meta": meta, "protocol": "standalone-fixed-delay-v1",
              "referee": Referee.profile, "splits": {}}
    for name in chosen:
        res = evaluate_seeds(player, student, SPLITS[name])
        report["splits"][name] = res
        print(
            f"[{name:8s}] entries={res['controlled_entries']}/{res['episodes_count']} "
            f"in_zone_kick={res['in_zone_kicks']}/{res['episodes_count']} "
            f"legal_goals={res['legal_goals']}/{res['episodes_count']} "
            f"frontal_zone_goals={res['frontal_zone_goals']}/{res['episodes_count']} "
            f"falls={res['falls']}/{res['episodes_count']} "
            f"med_heading={res['median_frontal_heading_deg']}deg",
            flush=True,
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved evaluation report to {args.output}")


if __name__ == "__main__":
    main()
