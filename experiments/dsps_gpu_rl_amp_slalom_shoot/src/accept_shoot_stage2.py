"""Complete frozen acceptance for Stage 2 Deployable 32x32 Vision+IMU Slalom->Shoot->2.5s Stand Student."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import subprocess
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


def probe_renderer(software):
    """Probe in a separate process so the workers never inherit a live EGL context."""
    os.environ.update(MUJOCO_GL="egl", LIBGL_ALWAYS_SOFTWARE="1" if software else "0")
    if software:
        os.environ["GALLIUM_DRIVER"] = "llvmpipe"
        mesa_icd = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
        if Path(mesa_icd).is_file():
            os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = mesa_icd
    code = """
import json, mujoco
from OpenGL import GL
ctx = mujoco.GLContext(32, 32)
ctx.make_current()
print(json.dumps({k: GL.glGetString(v).decode() for k,v in (
    ('renderer', GL.GL_RENDERER), ('vendor', GL.GL_VENDOR), ('gl_version', GL.GL_VERSION))}))
ctx.free()
"""
    info = json.loads(subprocess.check_output([sys.executable, "-c", code], text=True))
    if software and "llvmpipe" not in info["renderer"].lower():
        raise RuntimeError(f"Expected Mesa llvmpipe, got {info}")
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--software-gl", action="store_true")
    ap.add_argument("--full", action="store_true", help="Run all 519 cases even with --software-gl")
    ap.add_argument("--episodes", type=Path, help="Write per-case conditions and decisions to JSONL")
    args = ap.parse_args()
    info = probe_renderer(args.software_gl)
    print(info, flush=True)
    torch.set_num_threads(1)

    ckpt_p = Path(args.ckpt)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    sd = ck["model"]

    tvs._W_RUNNER = make_imu_runner(REPO / "experiments/dsps_gpu_rl_amp_slalom/plant")
    tvs._W_OFFSET = tuple(protocol()["offset_forward_left_m"])
    tvs._W_REG = json.loads((REPO / "experiments/dsps_multistep_tvlqr_dagger/results/registration_holdout_320.json").read_text())

    t0 = time.perf_counter()
    res = dict(
        checkpoint=ckpt_p.name,
        checkpoint_sha256=sha256_file(ckpt_p),
        **info,
        round=int(ck.get("round", -1)),
        param_count=sum(v.numel() for v in sd.values()),
    )
    ctx = mp.get_context("fork")

    reg = tvs._W_REG
    short = args.software_gl and not args.full
    keys = ["holdout_96", "historical_holdout_96", "multi_axis_holdout_96", "high_impulse_holdout_32"]
    suites = [
        ("regression", tvs._eval_s_off, [None, *reg["late"]]),
        *((k, tvs._eval_s_off, reg[k]) for k in keys),
        ("unseen_generalized_128", tvs._eval_s_gen, make_generalized_cases(128, seed=9999)),
        ("extreme_stress_64", tvs._eval_s_gen, make_extreme_stress_cases(64, seed=7777)),
    ]
    if short:
        suites = [
            ("llvmpipe_regression_7", *suites[0][1:]),
            ("llvmpipe_holdout_24", tvs._eval_s_off, reg["holdout_96"][::4]),
            ("llvmpipe_gen_unseen_24", tvs._eval_s_gen, make_generalized_cases(24, seed=9999)),
        ]
    res["cpu_1thread_latency"] = bench_latency(sd)
    all_320 = []
    with ctx.Pool(args.workers, initializer=tvs._worker_init, initargs=(sd, args.software_gl)) as pool, \
            open(args.episodes or os.devnull, "w", encoding="utf-8") as log:
        for name, func, cases in suites:
            rows = []
            for i, row in enumerate(pool.imap(func, cases, chunksize=1)):
                rows.append(row)
                print(json.dumps(dict(suite=name, index=i, condition=cases[i], result=row),
                                 default=lambda x: x.item()), file=log, flush=True)
            res[name] = summarize(rows)
            if name in keys:
                all_320.extend(rows)
            if not short and args.software_gl:
                if name == "holdout_96":
                    res["llvmpipe_holdout_24"] = summarize(rows[::4])
                if name == "unseen_generalized_128":
                    res["llvmpipe_gen_unseen_24"] = summarize(rows[:24])
                if name == "regression":
                    res["llvmpipe_regression_7"] = res[name]
            print(f"{name}  {res[name]['full_pass']} / {len(rows)}  ({time.perf_counter()-t0:.1f}s)", flush=True)
    if not short:
        if len(all_320) != 320:
            raise ValueError("Incomplete registration")
        res["official_320_total"] = summarize(all_320)

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
