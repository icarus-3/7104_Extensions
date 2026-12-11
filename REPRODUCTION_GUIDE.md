# Reproduction Guide (Native Linux & Windows WSL2)

This guide provides exact, end-to-end instructions to reproduce evaluation, interactive MuJoCo visualization, unit testing, report compilation, and optional GPU RL / DAgger training for both beyond-curriculum humanoid Q1 extensions:

1. **DSPS (Dribble around poles and take a shot)** — *Author: Long Yongtu (`MC64648`)*
2. **Receive & Shoot (Controlled Target-Zone Reception & Frontal Shooting)** — *Author: Zhu Ruijie (`MC65809`)*

All frozen checkpoints (`<= 32 MB`), scene XMLs, registration manifests, and standalone evaluation scripts are included in this repository. Only the Q1 robot `.STL` meshes / `q1_soccer.xml` environment from the official course repository [`MohismLab/master_project_q1_robot_soccer`](https://github.com/MohismLab/master_project_q1_robot_soccer) are linked externally to keep this repository lightweight.

---

## 1. Prerequisites & System Requirements

| Requirement | Native Linux (Ubuntu 22.04 / 24.04) | Windows 11 + WSL2 (Ubuntu 22.04 / 24.04) |
| :--- | :--- | :--- |
| **Python** | `3.10 – 3.12` (venv or conda) | `3.10 – 3.12` inside WSL2 Ubuntu |
| **CPU & RAM (Eval)** | `>= 8` cores, `>= 16 GB` RAM | `>= 8` cores, `>= 16 GB` allocated in `.wslconfig` |
| **GPU (Eval)** | Optional (`MUJOCO_GL=egl` NVIDIA GPU, or CPU `llvmpipe`) | Optional (CPU `llvmpipe` works out of the box; CUDA passthrough for GPU) |
| **GPU (Training)** | NVIDIA GPU `>= 24 GB` VRAM (CUDA 12.x) for `mujoco-warp` | NVIDIA GPU + Windows Game Ready/Studio Driver `>= 550` with WSL2 CUDA |
| **GUI Viewer** | X11 or Wayland (`DISPLAY` / `WAYLAND_DISPLAY`) | Built-in **WSLg** (Windows 11; verify `echo $DISPLAY` shows `:0`) |

### Windows WSL2 Memory & Swap Configuration (Recommended)

Before running parallel multi-worker MuJoCo evaluations on WSL2, ensure WSL2 has sufficient RAM by creating or editing `C:\Users\<YourWindowsUser>\.wslconfig` on Windows:

```ini
[wsl2]
memory=24GB
processors=16
swap=8GB
```

Then restart WSL2 from Windows PowerShell (`wsl --shutdown`) and reopen Ubuntu.

---

## 2. Environment Installation

### 2.1 System OpenGL / Rendering Libraries

Run once inside Ubuntu (both **Native Linux** and **WSL2**):

```bash
sudo apt-get update
sudo apt-get install -y \
  git python3-venv python3-dev \
  libgl1 libegl1 libgles2 libglx-mesa0 libosmesa6 libglfw3 \
  mesa-utils ffmpeg
```

> **WSL2 Note:** WSL2's software OpenGL renderer uses Mesa `llvmpipe` via EGL (`MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1`). For interactive GUI playback (`mujoco.viewer`), WSLg forwards OpenGL automatically when `DISPLAY=:0` is set.

### 2.2 Clone Repositories & Link Upstream Q1 Assets

```bash
# 1. Clone this extensions showcase repository
git clone https://github.com/icarus-3/7104_Extensions.git
cd 7104_Extensions

# 2. Clone the official course repository (for Q1 STL meshes & unmodified q1_soccer.xml)
git clone https://github.com/MohismLab/master_project_q1_robot_soccer.git ../master_project_q1_robot_soccer

# 3. Symlink Q1 meshes & textures for DSPS scene XMLs
bash scripts/setup_upstream_assets.sh ../master_project_q1_robot_soccer
```

### 2.3 Python Virtual Environment (Evaluation, GUI, Unit Tests & Reports)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Core runtime dependencies (CPU or GPU)
pip install "mujoco==3.17.0" numpy scipy pyyaml pytest matplotlib pillow typst

# Install PyTorch (choose ONE):
# Option A — NVIDIA GPU (CUDA 12.4, works on Native Linux & WSL2 with NVIDIA driver):
pip install torch --index-url https://download.pytorch.org/whl/cu124
# Option B — CPU-only (fast enough for all evaluations & Receive-and-Shoot <30s):
# pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### 2.4 Optional GPU-Parallel RL Training Dependencies (`mujoco-warp`)

Only required if re-running Stage 1 GPU-parallel RL training (not required to verify frozen checkpoints):

```bash
pip install warp-lang mujoco-warp
```

Verify CUDA visibility (on both Native Linux and WSL2):

```bash
python -c "import torch, mujoco; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'mujoco:', mujoco.__version__)"
```

---

## 3. Reproducing Extension 1: DSPS (Long Yongtu, `MC64648`)

Frozen checkpoints included:
- **Deployable Vision+IMU Student (`4.17M` params, `32 MB`):**
  `experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt`
- **Privileged Stage 1 RL+AMP Teacher (`15 MB`):**
  `experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_rl_amp_teacher_final.pt`

### 3.1 Verify Frozen DSPS Vision Student (Full Multi-Suite Acceptance)

**On Native Linux with NVIDIA Hardware EGL** *(matches paper headline `98.1%` on 320-case holdout, `86.7%` on unseen 360°)*:

```bash
MUJOCO_GL=egl python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_acceptance_egl.json \
  --workers 16
```

**On Windows WSL2 (or Headless CPU Linux via Mesa `llvmpipe`)**:

```bash
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 MESA_GL_VERSION_OVERRIDE=4.5 \
python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_acceptance_llvmpipe.json \
  --workers 8 --software-gl
```

> **Cross-Renderer Note:** Because the vision student was distilled on hardware NVIDIA EGL `32×32` frames, Mesa `llvmpipe` introduces minor software shading/anti-aliasing differences (archived cross-renderer transfer results are in `experiments/dsps_gpu_rl_amp_slalom_shoot/results/acceptance_llvmpipe_linux.json` and `acceptance_llvmpipe_wsl.json`).

### 3.2 Verify Frozen Privileged Teacher (CPU MuJoCo 3.17.0, No OpenGL Required)

```bash
python experiments/dsps_gpu_rl_amp_slalom_shoot/src/eval_shoot_official.py \
  experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_rl_amp_teacher_final.pt \
  --workers 12 --gen-n 128 --gen-seed 9001 --full
```

Expected: `103/103` (`100.0%`) official suite, `124/128` (`96.9%`) unseen 360° generalized suite (`128/128` goals + 2.5 s upright holds).

### 3.3 Interactive Real-Time 3D MuJoCo GUI Viewer (Linux Desktop & WSLg)

**Native Linux (X11/Wayland) or Windows 11 WSL2 (WSLg):**

```bash
# Random 360° start + mid-course physical push
MUJOCO_GL=glfw python experiments/dsps_gpu_rl_amp_slalom_shoot/src/play_dsps_gui.py \
  --mode gen --seed 9001 --idx 0 --speed 1.0

# Official nominal slalom start -> cut-in -> goal shot -> 2.5 s stand hold
MUJOCO_GL=glfw python experiments/dsps_gpu_rl_amp_slalom_shoot/src/play_dsps_gui.py \
  --mode official --speed 1.0
```

> **WSL2 GUI Tip:** If WSLg prints a GLX/DRI warning, prefix with `LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=glfw`. Use `--no-follow` to freely orbit the camera manually.

### 3.4 Optional Re-Training (Stage 1 GPU RL+AMP → Stage 2 Vision DAgger)

```bash
# Stage 1: Train 5-stage DSPS Teacher on GPU (8,192 parallel envs, ~20 min on 1 GPU)
python experiments/dsps_gpu_rl_amp_slalom_shoot/src/train_shoot_teacher.py

# Stage 2: Interactive Vision DAgger distillation (1,600 EGL episodes, ~6 min)
MUJOCO_GL=egl python experiments/dsps_gpu_rl_amp_slalom_shoot/src/train_vision_shoot.py
```

---

## 4. Reproducing Extension 2: Receive & Shoot (Zhu Ruijie, `MC65809`)

Frozen checkpoint included:
- **Single-Network Native 25° Camera Student (`RouteStudent`, `401,238` params, `1.61 MB`):**
  `experiments/receive_shoot_onboard_dagger_gpu_rl/checkpoints/zone_shoot_student_final.pt`
  (SHA-256: `8e01735f0286e6602e6ddfdb4c2c9750d31818d48406c982516b9ed0e3294af1`)

### 4.1 Verify Frozen `RouteStudent` on Unmodified Upstream MuJoCo (Linux & WSL2 CPU)

Requires **no GPU** and **no OpenGL** (`< 30 s` for all 60 disjoint seeds on CPU):

```bash
# Formal 40-seed benchmark (20 Original: 1890000-1890019 + 20 Held-Out: 1891000-1891019)
python experiments/receive_shoot_onboard_dagger_gpu_rl/src/evaluate_zone_shoot_student.py \
  --upstream ../master_project_q1_robot_soccer \
  --ckpt experiments/receive_shoot_onboard_dagger_gpu_rl/checkpoints/zone_shoot_student_final.pt \
  --split formal40 \
  --out /tmp/zone_shoot_formal40.json

# Full 60-seed benchmark (Original 20 + Held-Out 20 + Dev 20)
python experiments/receive_shoot_onboard_dagger_gpu_rl/src/evaluate_zone_shoot_student.py \
  --upstream ../master_project_q1_robot_soccer \
  --ckpt experiments/receive_shoot_onboard_dagger_gpu_rl/checkpoints/zone_shoot_student_final.pt \
  --split all60 \
  --out /tmp/zone_shoot_all60.json
```

Expected outcomes:
- **Legal Goals:** `40/40 (100.0%)` Formal 40, `60/60 (100.0%)` across all 60 seeds
- **Falls:** `0/40` (`0/60` across all 60 seeds)
- **Strict Standard Frontal In-Zone Goals:** `20/40 (50.0%)` Formal 40
- **Zero Ground Truth at Inference:** strictly consumes the unmodified `BoundedSoccerPlayer` native `25°` onboard camera `50×79` sensor buffer (`16×79 = 1,264D` newest window)

### 4.2 Run Track A Modular Waypoint Automated Test Suite (`124` Unit Tests)

```bash
PYTHONPATH=experiments/receive_shoot_waypoint_modular/src \
pytest -q experiments/receive_shoot_waypoint_modular/src/tests
```

Expected: `124 passed` (verifies `q1_soccer.xml` & `Q1.yaml` asset immutability, waypoint gates, `ReceivePolicy`, `ShotAlignment`, `LandingGate`, and rolling-ball kick envelopes).

---

## 5. Rebuilding Figures & Technical Reports (Linux & WSL2)

Both 5-page technical reports and all 6 publication-grade figures can be regenerated deterministically with one command:

```bash
PYTHON_BIN=.venv/bin/python bash reports/src/compile_reports.sh
```

Outputs:
- `reports/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf`
- `reports/Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf`
- High-resolution figures synced to `reports/src/figs/` and `docs/assets/`

---

## 6. Troubleshooting (Linux & WSL2)

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `FileNotFoundError: ...pelvis.STL` | Upstream Q1 meshes not linked | Run `bash scripts/setup_upstream_assets.sh /path/to/master_project_q1_robot_soccer` |
| `GladLoadGL failed` or `EGL` error on WSL2 | Missing software EGL env vars | Prefix DSPS commands with `MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1` |
| OOM kill during `--workers 16` in WSL2 | Default WSL2 memory cap (`50%` host RAM) | Increase `memory=24GB` in `C:\Users\<User>\.wslconfig` or use `--workers 6` |
| Slow CPU evaluation (`> 5 ms/tick`) | PyTorch OpenMP thread oversubscription | Prefix with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` |
| `mujoco.viewer` blank window on WSL2 | Hardware OpenGL mismatch in WSLg | Run with `LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=glfw` |
