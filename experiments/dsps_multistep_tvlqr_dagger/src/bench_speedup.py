"""Benchmark fork-CoW scaling, persistent multi-config pool reuse, and 25Hz CNN training throughput."""

import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

EXP = Path(__file__).resolve().parents[1]
LAB = EXP.parents[1]
P1 = LAB / "runs" / "neon-multistep-01"
OLD = LAB / "runs" / "early-recovery-04"
sys.path[:0] = [str(EXP / "src"), str(P1 / "src"), str(OLD / "src"), str(LAB / "src")]

from fast_runtime import FastEvalPool
from recovery_io import read


def mem_used_gb():
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        info[k] = int(v.strip().split()[0])
    return (info["MemTotal"] - info["MemAvailable"]) / (1024 * 1024)


def main():
    reg = read(EXP / "registration.json")
    dev_core = reg["development_core"]
    dev_lat = [c for c in reg["development_expand"] if c["subset"].startswith("lateral_")]
    regs = [None] + reg["late"]

    c2 = str(EXP / "v4-fit2-cam/student-03000.pt")
    c3 = str(EXP / "v4-fit3-cam/student-03200.pt")
    c4 = str(EXP / "v4-fit4-cam/student-03000.pt")

    cfg_single = dict(members=[(c4, False, 1.0)], res_fade_start=505, res_fade_end=518, rxy_tail_floor=0.3)
    cfg_f2 = dict(members=[(c2, True, 1.0)], res_fade_start=505, res_fade_end=518, rxy_tail_floor=0.3)
    cfg_ens3 = dict(members=[(c2, True, 1.0), (c3, True, 1.0), (c4, True, 1.0)], res_fade_start=505, res_fade_end=518, rxy_tail_floor=0.3)

    print("=== 1. Fork-CoW Worker Scaling Benchmark (dev_core = 128 cam single episodes) ===", flush=True)
    print("  (Previous baseline: 6 workers, no CoW/skip/cache = ~205 s for dev_core, ~347 s for core+lat+reg)", flush=True)
    best_w = 24
    best_t = 1e9
    for w in (12, 16, 24, 28):
        t0 = time.perf_counter()
        with FastEvalPool(workers=w, use_camera=True) as pool:
            rows = pool.eval_cases(dev_core, cfg_single)
            used_gb = mem_used_gb()
        dt = time.perf_counter() - t0
        v2 = sum(r["passed_v2"] for r in rows)
        nof = sum(r["no_fall"] for r in rows)
        print(f"  workers={w:2d} | dev_core(128)={dt:5.1f}s ({205.0/dt:4.1f}x vs 205s!) | v2={v2}/128 NoF={nof}/128 | WSL_used_RAM={used_gb:.2f} GB / 24 GB", flush=True)
        if dt < best_t:
            best_t = dt
            best_w = w

    print(f"\n=== 2. Persistent Pool Multi-Config Reuse (3 configs x 207 episodes = 621 cam episodes, workers={best_w}) ===", flush=True)
    print("  (Previous baseline in task-417: 343s + 347s + 464s = 1,154 s [19.2 min]!)", flush=True)
    t_all0 = time.perf_counter()
    with FastEvalPool(workers=best_w, use_camera=True) as pool:
        for name, cfg in [("single_f2_ema", cfg_f2), ("single_f4_raw", cfg_single), ("ens3_f2_f3_f4", cfg_ens3)]:
            tc0 = time.perf_counter()
            r_reg = pool.eval_cases(regs, cfg)
            r_core = pool.eval_cases(dev_core, cfg)
            r_lat = pool.eval_cases(dev_lat, cfg)
            dtc = time.perf_counter() - tc0
            print(
                f"  {name:16s} | reg={sum(x['passed_v2'] for x in r_reg)}/7 | "
                f"core={sum(x['passed_v2'] for x in r_core)}/128 (NoF={sum(x['no_fall'] for x in r_core)}) | "
                f"lat={sum(x['passed_v2'] for x in r_lat)}/72 | time={dtc:5.1f}s | RAM={mem_used_gb():.2f} GB",
                flush=True,
            )
    dt_all = time.perf_counter() - t_all0
    print(f"  TOTAL 3-config (621 cam episodes): {dt_all:.1f}s ({1154.0/dt_all:.1f}x faster than 1,154s!!)", flush=True)


if __name__ == "__main__":
    main()
