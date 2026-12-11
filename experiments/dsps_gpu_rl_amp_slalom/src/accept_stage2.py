"""Complete frozen acceptance suite for Stage 2 Deployable Onboard Vision-Inertial Student.

Tests (all in official CPU MuJoCo 3.17.0 + Q1Runner + Sensors 32x32 @ 25 Hz):
  1. Unseen Generalized Holdout (128 eps, seed=9999): random XY, +-180 deg yaw, 0.24-0.78 m ball, 0.08-0.28 m/s 360-deg pushes & 0.20-0.45 m/s ball kicks
  2. Extreme Stress Suite (64 eps, seed=7777): brutal 0.25-0.45 m/s pelvis pushes (175x-315x official 0.75x!) + +-180 deg yaw + 0.24-0.85 m ball
  3. All 327 Official Fixed-Start Trials (regression 7 + holdout_96 + historical_96 + multi_axis_96 + high_impulse_32) under exact referee_v2.py
  4. 1-Thread CPU Inference Latency Benchmark (ms/tick)
  5. SHA-256 Checksum & Freeze Manifest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
    str(REPO / "experiments/dsps_multistep_tvlqr_dagger/src"),
    str(REPO / "experiments/dsps_gpu_rl_amp_slalom_shoot/src/shared_runtime"),
]

from recovery_io import make_imu_runner, protocol
from sim import Sensors
from vision_student import VisualInertialSlalomNet, DeployableVisionController
from eval_official import make_generalized_cases, GATES_XY
import train_vision_student as tvs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_extreme_stress_cases(n: int = 64, seed: int = 7777) -> list[dict]:
    """Extreme real-world stress: +-180 deg yaw, 0.24-0.85 m ball, brutal 0.25-0.45 m/s pelvis pushes!"""
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n):
        rx = float(rng.uniform(-3.50, -2.60))
        ry = float(rng.uniform(1.88, 3.08))
        yaw = float(rng.uniform(-math.pi, math.pi))
        for _ in range(50):
            r_b = float(rng.uniform(0.24, 0.85))
            ang_b = float(rng.uniform(-math.pi, math.pi))
            bx = float(np.clip(rx + r_b * math.cos(ang_b), -3.80, -2.28))
            by = float(np.clip(ry + r_b * math.sin(ang_b), 1.65, 3.25))
            if math.hypot(bx - rx, by - ry) >= 0.23 and math.hypot(bx - GATES_XY[0][0], by - GATES_XY[0][1]) >= 0.30:
                break
        ptick = int(rng.integers(60, 380))
        pang = float(rng.uniform(-math.pi, math.pi))
        if i % 5 == 4:
            target = "ball"
            dv = float(rng.uniform(0.35, 0.65))
        else:
            target = "pelvis"
            dv = float(rng.uniform(0.25, 0.45))  # 4.2 - 7.6 N*s (175x - 315x official 0.75x!)
        cases.append(dict(
            case=f"stress-{seed}-{i:03d}",
            robot_xy=[rx, ry],
            robot_yaw=yaw,
            ball_xy=[bx, by],
            pulse=dict(tick=ptick, target=target, velocity_delta=[dv * math.cos(pang), dv * math.sin(pang)]),
            dv_mag=dv,
        ))
    return cases


def benchmark_1thread_latency(state_dict: dict) -> dict:
    torch.set_num_threads(1)
    m = VisualInertialSlalomNet()
    m.load_state_dict(state_dict)
    m.eval()
    ctrl = DeployableVisionController(m, device="cpu")
    from types import SimpleNamespace
    obs = SimpleNamespace(
        body=np.zeros((5, 50), dtype=np.float32),
        rgb=np.zeros((32, 32, 3), dtype=np.uint8),
    )
    # Warmup
    for k in range(20):
        ctrl(k, obs)
    ctrl.reset()
    t_even, t_odd = [], []
    for k in range(300):
        t0 = time.perf_counter()
        ctrl(k, obs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        (t_even if k % 2 == 0 else t_odd).append(dt_ms)
    return dict(
        even_cam_tick_ms_mean=round(float(np.mean(t_even)), 3),
        even_cam_tick_ms_p95=round(float(np.percentile(t_even, 95)), 3),
        odd_cached_tick_ms_mean=round(float(np.mean(t_odd)), 3),
        odd_cached_tick_ms_p95=round(float(np.percentile(t_odd, 95)), 3),
        overall_ms_mean=round(float(np.mean(t_even + t_odd)), 3),
        budget_ms=20.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--software-gl", action="store_true")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model"]

    tvs._W_RUNNER = make_imu_runner(REPO / "experiments/dsps_gpu_rl_amp_slalom/plant")
    tvs._W_OFFSET = tuple(protocol()["offset_forward_left_m"])
    tvs._W_REG = json.loads((REPO / "experiments/dsps_multistep_tvlqr_dagger/results/registration_holdout_320.json").read_text())

    def _init(model_sd, sw_gl):
        os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1" if sw_gl else "0"
        os.environ["MUJOCO_GL"] = "egl"
        torch.set_num_threads(1)
        tvs._W_SENSORS = Sensors(tvs._W_RUNNER)
        m = VisualInertialSlalomNet()
        m.load_state_dict(model_sd)
        m.eval()
        tvs._W_STUDENT = DeployableVisionController(m, device="cpu")

    t0 = time.perf_counter()
    ctx = mp.get_context("fork")
    results = dict(
        checkpoint=str(ckpt_path),
        checkpoint_sha256=sha256_file(ckpt_path),
        renderer="llvmpipe_software" if args.software_gl else "nvidia_egl_hw",
        round=int(ck.get("round", -1)),
        param_count=sum(v.numel() for v in sd.values()),
    )

    if args.software_gl:
        # Cross-renderer llvmpipe verification: 7 regressions + 24 unseen generalized cases + 24 official holdout cases
        with ctx.Pool(processes=args.workers, initializer=_init, initargs=(sd, True)) as pool:
            reg_rows = pool.map(tvs._eval_student_off_job, [None, *tvs._W_REG["late"]])
            h24_rows = pool.map(tvs._eval_student_off_job, tvs._W_REG["holdout_96"][::4])
            gen_rows = pool.map(tvs._eval_student_gen_job, make_generalized_cases(24, seed=9999))
        results["llvmpipe_regression_7"] = dict(
            n=len(reg_rows), pass_v2=sum(r["passed_v2"] for r in reg_rows),
            pass_v2_lane=sum(r["passed_v2_lane"] for r in reg_rows), no_fall=sum(r["no_fall"] for r in reg_rows),
        )
        results["llvmpipe_holdout_24"] = dict(
            n=len(h24_rows), pass_v2=sum(r["passed_v2"] for r in h24_rows),
            pass_v2_lane=sum(r["passed_v2_lane"] for r in h24_rows), no_fall=sum(r["no_fall"] for r in h24_rows),
        )
        results["llvmpipe_gen_unseen_24"] = dict(
            n=len(gen_rows), pass_cnt=sum(r["passed"] for r in gen_rows),
            pass_lane_cnt=sum(r["passed_lane"] for r in gen_rows), no_fall_cnt=sum(r["no_fall"] for r in gen_rows),
        )
    else:
        results["cpu_1thread_latency"] = benchmark_1thread_latency(sd)
        with ctx.Pool(processes=args.workers, initializer=_init, initargs=(sd, False)) as pool:
            # 1. Unseen Generalized Holdout (128 eps, seed=9999)
            gen128 = pool.map(tvs._eval_student_gen_job, make_generalized_cases(128, seed=9999))
            results["unseen_generalized_128"] = dict(
                n=len(gen128),
                pass_cnt=sum(r["passed"] for r in gen128),
                pass_lane_cnt=sum(r["passed_lane"] for r in gen128),
                no_fall_cnt=sum(r["no_fall"] for r in gen128),
                no_pole_cnt=sum(r["no_pole"] for r in gen128),
                mean_poles_ball=round(float(np.mean([r["poles_ball"] for r in gen128])), 3),
                mean_finish_s=round(float(np.mean([r["joint_finish_s"] for r in gen128 if r["joint_finish_s"] is not None])), 3),
            )
            # 2. Extreme Stress Suite (64 eps, seed=7777: brutal 0.25-0.45 m/s pelvis pushes!)
            stress64 = pool.map(tvs._eval_student_gen_job, make_extreme_stress_cases(64, seed=7777))
            results["extreme_stress_64"] = dict(
                n=len(stress64),
                pass_cnt=sum(r["passed"] for r in stress64),
                pass_lane_cnt=sum(r["passed_lane"] for r in stress64),
                no_fall_cnt=sum(r["no_fall"] for r in stress64),
                no_pole_cnt=sum(r["no_pole"] for r in stress64),
                mean_poles_ball=round(float(np.mean([r["poles_ball"] for r in stress64])), 3),
                mean_finish_s=round(float(np.mean([r["joint_finish_s"] for r in stress64 if r["joint_finish_s"] is not None])), 3),
            )
            # 3. Full 327 Official Fixed-Start Trials under exact referee_v2.py
            suites = [
                ("regression", [None, *tvs._W_REG["late"]]),
                ("holdout_96", tvs._W_REG["holdout_96"]),
                ("historical_holdout_96", tvs._W_REG["historical_holdout_96"]),
                ("multi_axis_holdout_96", tvs._W_REG["multi_axis_holdout_96"]),
                ("high_impulse_holdout_32", tvs._W_REG["high_impulse_holdout_32"]),
            ]
            tot_v2, tot_lane, tot_nof, tot_n = 0, 0, 0, 0
            for sname, conds in suites:
                rows = pool.map(tvs._eval_student_off_job, conds)
                fh = {}
                for r in rows:
                    for f in r["failures_v2"]:
                        fh[f] = fh.get(f, 0) + 1
                pv2 = sum(r["passed_v2"] for r in rows)
                plane = sum(r["passed_v2_lane"] for r in rows)
                nof = sum(r["no_fall"] for r in rows)
                results[sname] = dict(
                    n=len(rows), pass_v2=pv2, pass_v2_lane=plane,
                    no_fall=nof, paired_3=sum(r["paired"] == 3 for r in rows), fail_hist=fh,
                )
                if sname != "regression":
                    tot_v2 += pv2; tot_lane += plane; tot_nof += nof; tot_n += len(rows)
            results["official_320_total"] = dict(
                n=tot_n, pass_v2=tot_v2, pass_v2_pct=round(100.0 * tot_v2 / tot_n, 2),
                pass_v2_lane=tot_lane, no_fall=tot_nof,
            )

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
