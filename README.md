# Humanoid Q1 Soccer — Extended Tasks

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <strong><a href="README_zh.md">简体中文</a></strong> &nbsp;|&nbsp; <strong><a href="https://icarus-3.github.io/7104_Extensions/">Project Page (GitHub Pages) ↗</a></strong>
</p>

Two independent humanoid soccer extensions developed on the 22-DoF **Q1** robot in MuJoCo (`50 Hz` policy control over `500 Hz` torque-bounded dynamics), with EN/ZH technical reports, demo videos, frozen checkpoints, benchmark logs, and locked one-command Linux / WSL2 reproduction.

---

## Overview

| Extension | Author | Deployed Onboard Policy | Verified Performance | Technical Report |
| :--- | :--- | :--- | :--- | :--- |
| **1. DSPS** *(Dribble around poles and take a shot)* | **Long Yongtu** (`MC64648`) | Phase-free visual-inertial GRU (`4.17M` params, `25 Hz` `32×32` RGB + `50 Hz` IMU, `1.47 ms/tick` CPU) | **98.1%** (`314/320`) holdout on Native Linux NVIDIA EGL (**87.5%**, `280/320` zero-shot on Windows WSL2 Mesa `llvmpipe`); **86.7%** (`111/128`) unseen `360°`; **79.7%** (`51/64`) multi-push | **[English (PDF)](reports/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf)** · **[简体中文 (PDF)](reports/DSPS_Technical_Report_Long_Yongtu_MC64648_zh.pdf)** |
| **2. Dribble to Target Zone and Shoot** *(V3 Power-Stop)* | **Zhu Ruijie** (`MC65809`) | Single finite-window MLP (`RouteStudent`, `401K` params, `50×79` multi-scale pooled native `25°` camera history → `16×79`, `<0.3 ms/tick` CPU, unmodified `q1_soccer.xml`) | **72.5%** (`29/40`, `46/60` all) strict frontal in-zone goals; **40/40 (100%)** legal goals; **0/60 falls** (Mode A & B); **62.1%** (`18/29`) Mode-B full stops (`0.009 m/s` end speed); `2.29°` heading; `107` passing repo tests | **[English (PDF)](reports/Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf)** · **[简体中文 (PDF)](reports/Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809_zh.pdf)** |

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

Built on strictly unmodified `q1_soccer.xml` and `Q1.yaml` (`88` SHA-locked files, `107` passing automated tests in this repository — `100` modular + `7` release parity; `124` in the archived upstream development log), progressing from Track A modular waypoint control and V2 vision-fade anchoring (`20/40`, `0%` post-goal stop) to **V3 Power-Stop** (`0%` vision assistance throughout, phase-conditional anchor `1.0 → 0.10 → 0.0`, aim-weighted power shot + rollout penalty, smoothstep post-release braking): **`29/40 (72.5%)`** formal frontal zone goals (`14/20` original, `15/20` held-out; `46/60` across all 60 seeds), **`0/60` falls** in Mode A & Mode B, **`18/29 (62.1%)`** 5-criteria full stationary stops (`0.009 m/s` end speed), and **`2.29°`** median heading error.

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
├── reproduce.sh / RUN_WINDOWS.cmd / START_HERE.txt  # Locked 870-episode one-command runner (Ubuntu 24.04 / WSL2)
├── README.md / README_zh.md                         # English & Simplified Chinese overviews
├── REPRODUCTION_GUIDE.md                            # Detailed Native Linux & Windows WSL2 setup & commands
├── SHA256SUMS.txt                                   # Integrity manifest covering every tracked file
├── reproduce/                                       # Locked wheels.json, bundled Noto CJK fonts, 870-ep reference & tests
├── scripts/setup_upstream_assets.sh                 # Links bundled Q1 STL meshes & assets (no manual clone needed)
├── docs/                                            # GitHub Pages showcase site (EN/ZH)
├── reports/                                         # Compiled EN/ZH technical report PDFs + Typst/Matplotlib sources
└── experiments/
    ├── dsps_multistep_tvlqr_dagger/                 # DSPS Stage 1–3 baselines & 320-case manifest
    ├── dsps_gpu_rl_amp_slalom/                      # DSPS Stage 4 phase-free GPU RL+AMP slalom (99.4%)
    ├── dsps_gpu_rl_amp_slalom_shoot/                # DSPS Stage 5 final (98.1% EGL / 87.5% WSL2) + ckpts & videos
    ├── dribble_target_zone_shoot_modular/           # Target-Zone Track A modular baseline & 100 modular unit tests
    └── dribble_target_zone_shoot_gpu_rl/            # Target-Zone Track B RouteStudent (V2 anchor + V3 Power-Stop)
```

---

## Quickstart (One-Command Locked Verification on Ubuntu 24.04 & Windows WSL2)

The recommended entry point is `bash reproduce.sh`: it verifies `SHA256SUMS.txt`, creates an isolated Python 3.12 environment from SHA-256-locked wheels (`torch==2.9.0+cpu`, `mujoco==3.17.0`, `typst==0.15.2`, cached in `.q1-cache/`, zero global installs), runs all `107` tests and all **`870` episodes** (`231` DSPS teacher + `519` DSPS vision student under Mesa `llvmpipe` + `60` V3 Power-Stop Mode A/B + `60` V2 Anchor Mode A/B), and verifies `4/4` bit-identical EN/ZH PDFs.

```bash
git clone https://github.com/icarus-3/7104_Extensions.git
cd 7104_Extensions

# Full locked 870-episode verification (Ubuntu 24.04 or Windows 11 WSL2, no GPU needed):
bash reproduce.sh

# Fast modes:
bash reproduce.sh --check     # 107 tests + Mesa EGL preflight (~25 s)
bash reproduce.sh --rebuild   # Rebuild & check 4/4 bit-identical PDFs from reference/ (~15 s)
```

### Standalone Component Commands (Manual Locked Environment)

See [`REPRODUCTION_GUIDE.md`](REPRODUCTION_GUIDE.md) for full pinned setup (`reproduce/requirements.txt`), Native Linux NVIDIA EGL (`314/320 = 98.1%`), and optional GPU training:

```bash
bash scripts/setup_upstream_assets.sh

# 1a. DSPS — Native Linux NVIDIA EGL (expected: 314/320 = 98.1%)
MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_egl.json --workers 16

# 1b. DSPS — Windows WSL2 / CPU Mesa llvmpipe full 519-episode battery (expected: 280/320 = 87.5%)
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe MESA_GL_VERSION_OVERRIDE=4.5 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 \
python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_wsl.json --workers 8 --software-gl --full

# 2. Dribble to Target Zone and Shoot — V3 Power-Stop Mode A & B (Linux & WSL2 CPU < 20 s)
python experiments/dribble_target_zone_shoot_gpu_rl/src/evaluate_zone_shoot_student.py \
  --checkpoint experiments/dribble_target_zone_shoot_gpu_rl/checkpoints/zone_shoot_student_v3_power_stop.pt \
  --split formal40 --workers 8 --output /tmp/tzs_v3_formal40.json

# 3. Run all 107 repository tests & compile reports safely into runs/reports/ (leaves SHA256SUMS intact)
PYTHONPATH=experiments/dribble_target_zone_shoot_modular/src:experiments/dribble_target_zone_shoot_modular/src/vendor:experiments/dsps_gpu_rl_amp_slalom_shoot/src:experiments/dribble_target_zone_shoot_gpu_rl/src:reproduce \
pytest -q experiments/dribble_target_zone_shoot_modular/src/tests reproduce/tests
bash reports/src/compile_reports.sh
```
