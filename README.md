# Humanoid Q1 Soccer — Beyond-Curriculum Extensions Showcase

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <strong><a href="README_zh.md">简体中文</a></strong>
</p>

> **Interactive Showcase Page (GitHub Pages):** **[`https://icarus-3.github.io/7104_Extensions/`](https://icarus-3.github.io/7104_Extensions/)**  
> **Full Reproduction Guide (Native Linux & Windows WSL2):** **[`REPRODUCTION_GUIDE.md`](REPRODUCTION_GUIDE.md)**

This repository presents two independent beyond-curriculum humanoid robotics extensions developed on the 22-DoF **Q1** robot in MuJoCo (`50 Hz` policy control over `500 Hz` torque-bounded dynamics), complete with independent 5-page technical reports, demonstration videos, frozen deployable checkpoints, ablation benchmarks, and Native Linux / Windows WSL2 reproduction guides.

---

## Extensions Overview

| Extension | Author | Core Challenge | Deployed Onboard Policy | Headline Verified Performance | Technical Report |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. DSPS** *(Dribble around poles and take a shot)* | **Long Yongtu** (`MC64648`) | Acquire free ball from arbitrary `360°` poses, S-weave 3 poles under mid-course physical pushes, cut into penalty box, score high-speed goal, and hold `2.50 s` calm upright stance | Single phase-free visual-inertial GRU (`4.17M` params, `25 Hz` `32×32` RGB + `50 Hz` proprio/IMU, `1.47 ms/tick` CPU, zero fixed phase clock) | **98.1%** (`314/320`, CI `[96.0%, 99.1%]`) official 320 holdout (`99.7%` goals + `2.5s` stand, `3.19 m/s` shot); **86.7%** (`111/128`) unseen `360°` init+push; **79.7%** (`51/64`) multi-push stress | **[English (PDF)](reports/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf)** · **[简体中文 (PDF)](reports/DSPS_Technical_Report_Long_Yongtu_MC64648_zh.pdf)** |
| **2. Receive & Shoot** *(Target-Zone Control & Frontal Shooting)* | **Zhu Ruijie** (`MC65809`) | Controlled ball reception/delivery into `[5.5, 0.0] ± 0.35 m` target zone under unmodified near-zero rolling friction and `0.75 m` fixed `25°` camera blind zone, followed by confirmed frontal in-zone shot & post-goal balance | Single finite-window MLP (`RouteStudent`, `401K` params, `1.61 MB`, `<0.3 ms/tick` CPU, `16×79` native `25°` camera history, zero state machine, unmodified `q1_soccer.xml`) | **40/40 (100%)** legal goals (`60/60` all seeds); **34/40 (85.0%)** controlled entries; **20/40 (50.0%)** strict frontal in-zone goals (`33/60` all); **0/60 falls**; `4.47°` frontal heading error; `124` passing tests | **[English (PDF)](reports/Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf)** · **[简体中文 (PDF)](reports/Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809_zh.pdf)** |

---

## Extension 1: DSPS — Dribble Around Poles and Take a Shot

**Author:** Long Yongtu (`MC64648`)

### Architecture & Method Progression

Across five sequential methodological stages—from open-loop replay and single-window local recovery (`0.0%`, `0/320`), through multi-step TV-LQR + Neural-LQG distillation (`30.3%`, `97/320`) and optical-flow DAgger ensembles (`49.7%`, `159/320`), to phase-free GPU-parallel RL+AMP Slalom (`99.4%`, `318/320`) and full 5-stage **DSPS**—we eliminate dependence on a fixed nominal phase clock via a two-stage **Asymmetric GPU RL+AMP Teacher (`8,192` CUDA-Graph envs in `mujoco-warp`) → Interactive Vision DAgger Student** framework.

<p align="center">
  <img src="docs/assets/dsps/dsps_fig1_architecture.png" alt="DSPS Two-Stage Architecture" width="96%"/>
</p>

### Quantitative Results & Ablations

<p align="center">
  <img src="docs/assets/dsps/dsps_fig3_benchmark_uncertainty.png" alt="DSPS Benchmark and Uncertainty Analysis" width="96%"/>
</p>

### DSPS Demonstration Videos (`32×32` Pure Onboard Vision Student)

| Scenario | Description | Video File |
| :--- | :--- | :--- |
| **Official Slalom → Cut-In → Goal → 2.5 s Stand** | Nominal course start, 3-pole S-weave, penalty-box cut-in, `~3.2 m/s` goal strike, and calm `2.50 s` upright stand hold | [`dsps_official_slalom_goal_stand.mp4`](experiments/dsps_gpu_rl_amp_slalom_shoot/videos/dsps_official_slalom_goal_stand.mp4) |
| **Unseen 360° Random Spawn + Mid-Course Push** | Randomized robot/ball spawn + mid-course physical perturbation, full S-weave, goal shot, and upright hold | [`dsps_random_360_push_goal_stand.mp4`](experiments/dsps_gpu_rl_amp_slalom_shoot/videos/dsps_random_360_push_goal_stand.mp4) |
| **Backwards Yaw Start + Mid-Course Push** | Robot initialized facing away from the course (`≈ 180°` yaw), turns around, acquires ball, completes 3 poles, scores, and stands upright | [`dsps_backwards_yaw_push_goal_stand.mp4`](experiments/dsps_gpu_rl_amp_slalom_shoot/videos/dsps_backwards_yaw_push_goal_stand.mp4) |

---

## Extension 2: Receive & Shoot — Target-Zone Reception & Frontal Shooting

**Author:** Zhu Ruijie (`MC65809`)

### Architecture & Physics-Grounded Progression

Controlled roll-out diagnostics on unmodified `q1_soccer.xml` identified two physical constraints: (1) near-zero rolling resistance (`-4×10⁻⁶` to `-9×10⁻⁶ m/s²`), making wait-for-stop reception physically infeasible (`0/20`), and (2) the fixed `25°` downward-pitched camera's `0.75 m` close-range blind zone with `0.12 s` latency and `10%` frame dropout. Starting from Track A (**Modular Waypoint Receive–Align–Shoot** + landing-aware recovery raising standing goals `1/5–2/5 → 4/5`), Track B trains a single compact **`RouteStudent` (`401K` params)** from random initialization via filtered BC, 5-round iterative DAgger, and **policy-anchored GPU-parallel RL** (`mujoco-warp`, `22.94M` transitions in `16.4 min`) with vision-assistance fading completely to `0%` over updates `1–150` followed by `550` pure native-camera updates.

<p align="center">
  <img src="docs/assets/receive_and_shoot/rs_fig1_architecture.png" alt="Receive and Shoot Progressive Architecture" width="96%"/>
</p>

### Quantitative Results, Ablations & Split Consistency

<p align="center">
  <img src="docs/assets/receive_and_shoot/rs_fig3_ablations_uncertainty.png" alt="Receive and Shoot Ablations and Uncertainty Analysis" width="96%"/>
</p>

### Receive & Shoot Demonstration Videos (`100%` Native `25°` Onboard Camera `RouteStudent`)

| Scenario | Description | Video File |
| :--- | :--- | :--- |
| **Formal Original Seed `1890000`** | Clean controlled target-zone entry, confirmed frontal in-zone shot, legal goal at `6.92 s`, upright post-goal balance | [`zone_shoot_original_1890000.mp4`](experiments/receive_shoot_onboard_dagger_gpu_rl/videos/zone_shoot_original_1890000.mp4) |
| **Formal Held-Out Seed `1891011`** | Unseen held-out initialization, frontal alignment inside `[5.5, 0.0] ± 0.35 m`, confirmed in-zone goal with zero fall | [`zone_shoot_heldout_1891011.mp4`](experiments/receive_shoot_onboard_dagger_gpu_rl/videos/zone_shoot_heldout_1891011.mp4) |
| **Formal Held-Out Seed `1891019`** | Unseen held-out lateral offset, controlled reception/delivery, frontal in-zone strike, upright finish | [`zone_shoot_heldout_1891019.mp4`](experiments/receive_shoot_onboard_dagger_gpu_rl/videos/zone_shoot_heldout_1891019.mp4) |

---

## Repository Structure (Method-Based Organization)

```text
7104_Extensions/
├── README.md                                        # Project overview & showcase landing page (English)
├── README_zh.md                                     # Simplified Chinese README (简体中文说明)
├── REPRODUCTION_GUIDE.md                            # Complete Native Linux & Windows WSL2 guide
├── SHA256SUMS.txt                                   # Checksums for reports, checkpoints, and demo videos
├── scripts/
│   └── setup_upstream_assets.sh                     # Symlinks Q1 STL meshes from official course repo
├── docs/                                            # GitHub Pages interactive showcase site
│   ├── index.html                                   # Self-contained responsive web showcase (HTML5 videos + PDFs)
│   └── assets/                                      # Figures, EN/ZH PDFs, and h264 MP4 clips for web viewing
├── reports/
│   ├── DSPS_Technical_Report_Long_Yongtu_MC64648.pdf
│   ├── DSPS_Technical_Report_Long_Yongtu_MC64648_zh.pdf
│   ├── Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf
│   ├── Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809_zh.pdf
│   └── src/                                         # Typst EN/ZH report sources, figure scripts, compile_reports.sh
└── experiments/
    ├── dsps_multistep_tvlqr_dagger/                 # DSPS baseline: 320-case manifest, TV-LQR & optical-flow DAgger (49.7%)
    ├── dsps_gpu_rl_amp_slalom/                      # DSPS milestone: phase-free GPU RL+AMP 3-pole slalom (99.4%) + scene XMLs
    ├── dsps_gpu_rl_amp_slalom_shoot/                # DSPS final champion: 5-stage slalom->shot->2.5s stand (98.1%) + ckpts & videos
    ├── receive_shoot_waypoint_modular/              # Receive & Shoot Track A: modular waypoint pipeline, ablations & 124 tests
    └── receive_shoot_onboard_dagger_gpu_rl/         # Receive & Shoot Track B: final V2 RouteStudent (40/40 goals, 0/60 falls) + ckpt & videos
```

---

## Quickstart (Native Linux & Windows WSL2)

See **[`REPRODUCTION_GUIDE.md`](REPRODUCTION_GUIDE.md)** for full dependency installation, `.wslconfig` memory tuning, and GPU training instructions.

```bash
# 1. Clone this repository and the official course assets
git clone https://github.com/icarus-3/7104_Extensions.git
git clone https://github.com/MohismLab/master_project_q1_robot_soccer.git
cd 7104_Extensions
bash scripts/setup_upstream_assets.sh ../master_project_q1_robot_soccer

# 2. Verify DSPS (Long Yongtu, MC64648) — Native Linux NVIDIA EGL:
MUJOCO_GL=egl python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_eval.json --workers 16
# (On Windows WSL2 / CPU software EGL, add: LIBGL_ALWAYS_SOFTWARE=1 ... --software-gl --workers 8)

# 3. Verify Receive & Shoot (Zhu Ruijie, MC65809) — Linux & WSL2 CPU (<30 s, no GPU needed):
python experiments/receive_shoot_onboard_dagger_gpu_rl/src/evaluate_zone_shoot_student.py \
  --upstream ../master_project_q1_robot_soccer \
  --ckpt experiments/receive_shoot_onboard_dagger_gpu_rl/checkpoints/zone_shoot_student_final.pt \
  --split formal40 --out /tmp/zone_shoot_formal40.json

# 4. Run Receive & Shoot 124 modular unit tests:
PYTHONPATH=experiments/receive_shoot_waypoint_modular/src \
pytest -q experiments/receive_shoot_waypoint_modular/src/tests
```
