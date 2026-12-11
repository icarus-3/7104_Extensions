"""Complete frozen acceptance for Stage 2 Deployable 32x32 Vision+IMU Slalom->Shoot->2.5s Stand Student."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
    str(REPO / "experiments/dsps_multistep_tvlqr_dagger/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
]

from recovery_io import make_imu_runner, protocol
from sim import Sensors
from eval_official import make_generalized_cases
from accept_stage2 import make_extreme_stress_cases
from vision_shoot_student import VisualInertialSlalomShootNet, DeployableVisionShootController
import train_vision_shoot as tvs


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def bench_latency(sd: dict) -> dict:
    torch.set_num_threads(1)
    m = VisualInertialSlalomShootNet(); m.load_state_dict(sd); m.eval()
    ctrl = DeployableVisionShootController(m, device="cpu")
    obs = SimpleNamespace(body=np.zeros((5, 50), dtype=np.float32), rgb=np.zeros((32, 32, 3), dtype=np.uint8))
    for k in range(20):
        ctrl(k, obs)
    ctrl.reset()
    te, to = [], []
    for k in range(300):
        t0 = time.perf_counter(); ctrl(k, obs); ms = (time.perf_counter() - t0) * 1000.0
        (te if k % 2 == 0 else to).append(ms)
    return dict(
        even_cam_ms_mean=round(float(np.mean(te)), 3),
        odd_cached_ms_mean=round(float(np.mean(to)), 3),
        overall_ms_mean=round(float(np.mean(te + to)), 3),
        budget_ms=20.0,
    )


def summarize(rows: list[dict]) -> dict:
    gt = [r["goal_time_s"] for r in rows if r["goal_time_s"] is not None and r["goal_scored"]]
    sv = [r["shot_speed_mps"] for r in rows if r["shot_speed_mps"] is not None]
    gy = [abs(r["goal_y_m"]) for r in rows if r["goal_y_m"] is not None and r["goal_scored"]]
    return dict(
        n=len(rows),
        full_pass=sum(r["full_pass"] for r in rows),
        full_pass_pct=round(100.0 * sum(r["full_pass"] for r in rows) / max(1, len(rows)), 2),
        slalom_ok=sum(r["slalom_ok"] for r in rows),
        chains_p12_ok=sum(r["chains_p12_ok"] for r in rows),
        goal_scored=sum(r["goal_scored"] for r in rows),
        stand_ok=sum(r["stand_ok"] for r in rows),
        no_fall=sum(r["no_fall"] for r in rows),
        no_pole=sum(r["no_pole"] for r in rows),
        outside_net=sum(r["robot_outside_net"] for r in rows),
        mean_goal_s=None if not gt else round(float(np.mean(gt)), 2),
        mean_shot_mps=None if not sv else round(float(np.mean(sv)), 2),
        mean_abs_goal_y_m=None if not gy else round(float(np.mean(gy)), 3),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--software-gl", action="store_true")
    args = ap.parse_args()

    ckpt_p = Path(args.ckpt)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    sd = ck["model"]

    tvs._W_RUNNER = make_imu_runner(REPO / "experiments/dsps_gpu_rl_amp_slalom/plant")
    tvs._W_OFFSET = tuple(protocol()["offset_forward_left_m"])
    tvs._W_REG = json.loads((REPO / "experiments/dsps_multistep_tvlqr_dagger/results/registration_holdout_320.json").read_text())

    t0 = time.perf_counter()
    res = dict(
        checkpoint=str(ckpt_p),
        checkpoint_sha256=sha256_file(ckpt_p),
        renderer="llvmpipe_software" if args.software_gl else "nvidia_egl_hw",
        round=int(ck.get("round", -1)),
        param_count=sum(v.numel() for v in sd.values()),
    )
    ctx = mp.get_context("fork")

    if args.software_gl:
        with ctx.Pool(args.workers, initializer=tvs._worker_init, initargs=(sd, True)) as pool:
            res["llvmpipe_regression_7"] = summarize(pool.map(tvs._eval_s_off, [None, *tvs._W_REG["late"]]))
            res["llvmpipe_holdout_24"] = summarize(pool.map(tvs._eval_s_off, tvs._W_REG["holdout_96"][::4]))
            res["llvmpipe_gen_unseen_24"] = summarize(pool.map(tvs._eval_s_gen, make_generalized_cases(24, seed=9999)))
    else:
        res["cpu_1thread_latency"] = bench_latency(sd)
        with ctx.Pool(args.workers, initializer=tvs._worker_init, initargs=(sd, False)) as pool:
            res["unseen_generalized_128"] = summarize(pool.map(tvs._eval_s_gen, make_generalized_cases(128, seed=9999)))
            res["extreme_stress_64"] = summarize(pool.map(tvs._eval_s_gen, make_extreme_stress_cases(64, seed=7777)))
            suites = [
                ("regression", [None, *tvs._W_REG["late"]]),
                ("holdout_96", tvs._W_REG["holdout_96"]),
                ("historical_holdout_96", tvs._W_REG["historical_holdout_96"]),
                ("multi_axis_holdout_96", tvs._W_REG["multi_axis_holdout_96"]),
                ("high_impulse_holdout_32", tvs._W_REG["high_impulse_holdout_32"]),
            ]
            all_320 = []
            for sname, conds in suites:
                rows = pool.map(tvs._eval_s_off, conds)
                res[sname] = summarize(rows)
                if sname != "regression":
                    all_320.extend(rows)
            res["official_320_total"] = summarize(all_320)

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
