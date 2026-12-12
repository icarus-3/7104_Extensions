# Humanoid Q1 Soccer — Extended Tasks

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <strong><a href="README_zh.md">简体中文</a></strong> &nbsp;|&nbsp; <strong><a href="https://icarus-3.github.io/7104_Extensions/">Project Page (GitHub Pages) ↗</a></strong>
</p>

Two independent humanoid soccer extensions developed on the 22-DoF **Q1** robot in MuJoCo (`50 Hz` policy control over `500 Hz` torque-bounded dynamics), with 5-page EN/ZH technical reports, demo videos, frozen checkpoints, benchmark logs, and Linux / WSL2 reproduction scripts.

---

## Overview

| Extension | Author | Deployed Onboard Policy | Verified Performance | Technical Report |
| :--- | :--- | :--- | :--- | :--- |
| **1. DSPS** *(Dribble around poles and take a shot)* | **Long Yongtu** (`MC64648`) | Phase-free visual-inertial GRU (`4.17M` params, `25 Hz` `32×32` RGB + `50 Hz` IMU, `1.47 ms/tick` CPU) | **98.1%** (`314/320`) holdout on Native Linux NVIDIA EGL (**87.5%**, `280/320` zero-shot on Windows WSL2 Mesa `llvmpipe`); **86.7%** (`111/128`) unseen `360°`; **79.7%** (`51/64`) multi-push | **[English (PDF)](reports/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf)** · **[简体中文 (PDF)](reports/DSPS_Technical_Report_Long_Yongtu_MC64648_zh.pdf)** |
| **2. Dribble to Target Zone and Shoot** *(V3 Power-Stop)* | **Zhu Ruijie** (`MC65809`) | Single finite-window MLP (`RouteStudent`, `401K` params, `16×79` native `25°` camera history, `<0.3 ms/tick` CPU, unmodified `q1_soccer.xml`) | **72.5%** (`29/40`, `46/60` all) strict frontal in-zone goals; **40/40 (100%)** legal goals; **0/60 falls** (Mode A & B); **62.1%** (`18/29`) Mode-B full stops (`0.009 m/s` end speed); `2.29°` heading; `124` passing tests | **[English (PDF)](reports/Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf)** · **[简体中文 (PDF)](reports/Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809_zh.pdf)** |

---

## 1. DSPS — Dribble Around Poles and Take a Shot

**Author:** Long Yongtu (`MC64648`)

A two-stage **GPU-Parallel RL+AMP Teacher (`8,192` CUDA-Graph envs in `mujoco-warp`) → Interactive Vision DAgger Student** framework covering ball acquisition from arbitrary `360°` spawns, 3-pole S-dribbling under mid-course pushes, penalty-box cut-in, `~3.2 m/s` goal shooting, and `2.50 s` upright balance outside the net.

<p align="center">
  <img src="docs/assets/dsps/dsps_fig3_benchmark_uncertainty.png" alt="DSPS Benchmark and Cross-Renderer Transfer" width="96%"/>
</p>

**Demo Videos:**
- [`dsps_official_slalom_goal_stand.mp4`](experiments/dsps_gpu_rl_amp_slalom_shoot/videos/dsps_official_slalom_goal_stand.mp4) — Nominal start, 3-pole S-weave, goal strike, `2.50 s` stand hold
- [`dsps_random_360_push_goal_stand.mp4`](experiments/dsps_gpu_rl_amp_slalom_shoot/videos/dsps_random_360_push_goal_stand.mp4) — Unseen `360°` spawn + mid-course pelvis push
- [`dsps_backwards_yaw_push_goal_stand.mp4`](experiments/dsps_gpu_rl_amp_slalom_shoot/videos/dsps_backwards_yaw_push_goal_stand.mp4) — Backwards (`≈ 180°`) start + mid-course push

---

## 2. Dribble to Target Zone and Shoot (V3 Power-Stop)

**Author:** Zhu Ruijie (`MC65809`)

Built on strictly unmodified `q1_soccer.xml` and `Q1.yaml` (`88` SHA-locked files, `124` passing tests), progressing from Track A modular waypoint control and V2 vision-fade anchoring (`20/40`, `0%` post-goal stop) to **V3 Power-Stop** (`0%` vision assistance throughout, phase-conditional anchor `1.0 → 0.10 → 0.0`, aim-weighted power shot + rollout penalty, smoothstep post-release braking): **`29/40 (72.5%)`** formal frontal zone goals (`14/20` original, `15/20` held-out; `46/60` across all 60 seeds), **`0/60` falls** in Mode A & Mode B, **`18/29 (62.1%)`** 5-criteria full stationary stops (`0.009 m/s` end speed), and **`2.29°`** median heading error.

<p align="center">
  <img src="docs/assets/dribble_target_zone_shoot/v3_replay_qa.png" alt="V3 Power-Stop 4-Episode Visual Audit" width="96%"/>
</p>

<p align="center">
  <img src="docs/assets/dribble_target_zone_shoot/tzs_fig3_ablations_uncertainty.png" alt="Dribble to Target Zone and Shoot Ablations and V2 vs V3" width="96%"/>
</p>

**V3 Power-Stop Demo Videos (`1.50 s` closed-loop post-goal braking):**
- [`v3_original_1890019.mp4`](experiments/dribble_target_zone_shoot_gpu_rl/videos/v3_original_1890019.mp4) — Original `1890019`: `2.12 m/s` shot (`1.48°`), goal `@ 5.20 s`, full stop `@ 1.60 s` → `0.005 m/s`
- [`v3_original_1890016.mp4`](experiments/dribble_target_zone_shoot_gpu_rl/videos/v3_original_1890016.mp4) — Original `1890016`: `1.68 m/s` shot (`0.16°`), goal `@ 5.79 s`, full stop `@ 1.63 s` → `0.001 m/s`
- [`v3_held_1891007.mp4`](experiments/dribble_target_zone_shoot_gpu_rl/videos/v3_held_1891007.mp4) — Held-out `1891007`: `2.24 m/s` peak shot (`1.53°`), goal `@ 5.18 s`, full stop `@ 1.67 s` → `0.002 m/s`
- [`v3_held_1891001.mp4`](experiments/dribble_target_zone_shoot_gpu_rl/videos/v3_held_1891001.mp4) — Held-out `1891001`: `1.49 m/s` shot (`0.51°`), goal `@ 5.98 s`, full stop `@ 1.73 s` → `0.001 m/s`

---

## Repository Layout

```text
7104_Extensions/
├── README.md / README_zh.md                         # English & Simplified Chinese overviews
├── REPRODUCTION_GUIDE.md                            # Native Linux & Windows WSL2 setup & commands
├── SHA256SUMS.txt                                   # Checksums for reports, checkpoints & videos
├── scripts/setup_upstream_assets.sh                 # Symlinks Q1 STL meshes from official course repo
├── docs/                                            # GitHub Pages showcase site (EN/ZH)
├── reports/                                         # Compiled EN/ZH 5-page PDFs + Typst/Matplotlib sources
└── experiments/
    ├── dsps_multistep_tvlqr_dagger/                 # DSPS Stage 1–3 baselines & 320-case manifest
    ├── dsps_gpu_rl_amp_slalom/                      # DSPS Stage 4 phase-free GPU RL+AMP slalom (99.4%)
    ├── dsps_gpu_rl_amp_slalom_shoot/                # DSPS Stage 5 final (98.1% EGL / 87.5% WSL2) + ckpts & videos
    ├── dribble_target_zone_shoot_modular/           # Target-Zone Track A modular baseline & 124 tests
    └── dribble_target_zone_shoot_gpu_rl/            # Target-Zone Track B RouteStudent (V2 anchor + V3 Power-Stop)
```

---

## Quickstart (Linux & Windows WSL2)

See [`REPRODUCTION_GUIDE.md`](REPRODUCTION_GUIDE.md) for full environment setup and GPU training details.

```bash
git clone https://github.com/icarus-3/7104_Extensions.git
git clone https://github.com/MohismLab/master_project_q1_robot_soccer.git
cd 7104_Extensions && bash scripts/setup_upstream_assets.sh ../master_project_q1_robot_soccer

# 1. DSPS (Native Linux NVIDIA EGL -> 314/320 = 98.1%; on WSL2 add LIBGL_ALWAYS_SOFTWARE=1 ... --software-gl -> 280/320 = 87.5%)
MUJOCO_GL=egl python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_eval.json --workers 16

# 2. Dribble to Target Zone and Shoot — V3 Power-Stop (Linux & WSL2 CPU < 30 s, unmodified upstream XML)
python experiments/dribble_target_zone_shoot_gpu_rl/src/evaluate_zone_shoot_student.py \
  --upstream ../master_project_q1_robot_soccer \
  --checkpoint experiments/dribble_target_zone_shoot_gpu_rl/checkpoints/zone_shoot_student_v3_power_stop.pt \
  --split formal40 --out /tmp/tzs_v3_formal40.json

# 3. 124 unit tests & rebuild all EN/ZH PDF reports
PYTHONPATH=experiments/dribble_target_zone_shoot_modular/src pytest -q experiments/dribble_target_zone_shoot_modular/src/tests
PYTHON_BIN=.venv/bin/python bash reports/src/compile_reports.sh
```
