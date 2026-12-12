# Reproduction Guide (Native Linux & Windows WSL2)

End-to-end instructions to reproduce evaluation, interactive MuJoCo visualization, unit testing, report compilation, and optional GPU RL training for both independent Humanoid Q1 extensions:

1. **DSPS (Dribble around poles and take a shot)** — *Long Yongtu (`MC64648`)*
2. **Dribble to Target Zone and Shoot (V3 Power-Stop)** — *Zhu Ruijie (`MC65809`)*

Only the Q1 robot `.STL` meshes and unmodified `q1_soccer.xml` from [`MohismLab/master_project_q1_robot_soccer`](https://github.com/MohismLab/master_project_q1_robot_soccer) are linked externally.

---

## 1. System Requirements & WSL2 Memory Setup

| Requirement | Native Linux (Ubuntu 22.04 / 24.04) | Windows 11 + WSL2 (Ubuntu 22.04 / 24.04) |
| :--- | :--- | :--- |
| **Python** | `3.10 – 3.12` | `3.10 – 3.12` inside WSL2 |
| **CPU & RAM (Eval)** | `>= 8` cores, `>= 16 GB` RAM | `>= 8` cores, `>= 16 GB` via `.wslconfig` |
| **OpenGL / GPU (Eval)** | NVIDIA EGL (`MUJOCO_GL=egl`, reproduces `314/320`) | Mesa `llvmpipe` software EGL (reproduces `280/320`) |
| **GPU (Training)** | NVIDIA GPU `>= 24 GB` VRAM (CUDA 12.x) | NVIDIA GPU + Windows Driver `>= 550` with WSL2 CUDA |

On Windows WSL2, create or update `C:\Users\<YourWindowsUser>\.wslconfig` before multi-worker evaluation, then run `wsl --shutdown`:

```ini
[wsl2]
memory=24GB
processors=16
swap=8GB
```

---

## 2. Environment Setup (Linux & WSL2)

```bash
# 1. System OpenGL libraries
sudo apt-get update && sudo apt-get install -y \
  git python3-venv python3-dev \
  libgl1 libegl1 libgles2 libglx-mesa0 libosmesa6 libglfw3 mesa-utils ffmpeg

# 2. Clone both repositories and link Q1 STL meshes
git clone https://github.com/icarus-3/7104_Extensions.git
git clone https://github.com/MohismLab/master_project_q1_robot_soccer.git
cd 7104_Extensions
bash scripts/setup_upstream_assets.sh ../master_project_q1_robot_soccer

# 3. Python environment
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install "mujoco==3.17.0" numpy scipy pyyaml pytest matplotlib pillow typst
pip install torch --index-url https://download.pytorch.org/whl/cu124  # or .../whl/cpu for CPU-only

# Optional (for GPU-parallel RL retraining only):
# pip install warp-lang mujoco-warp
```

---

## 3. Extension 1: DSPS (`Long Yongtu, MC64648`)

### 3.1 Frozen Vision Student Acceptance (Full 320 + 128 + 64 Battery)

**Native Linux with NVIDIA Hardware EGL** *(training renderer — expected: `314/320 = 98.1%` holdout, `111/128 = 86.7%` unseen `360°`, `51/64 = 79.7%` stress)*:

```bash
MUJOCO_GL=egl python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_acceptance_egl.json --workers 16
```

**Windows WSL2 / CPU Mesa `llvmpipe`** *(zero-shot software rasterizer — expected: `280/320 = 87.5%` holdout, `93/128 = 72.7%` unseen `360°`, `40/64 = 62.5%` stress; pass `--quick` for a 55-episode smoke test)*:

```bash
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 \
python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_acceptance_wsl.json --workers 8 --software-gl
```

> **Cross-Renderer Note:** MuJoCo physics and the privileged teacher are 100% identical across Linux and WSL2 (`103/103` official, `128/128` unseen `360°`). The `-10.6 pp` difference (`314/320 → 280/320`) under Mesa `llvmpipe` arises from `32×32` `4×` MSAA sub-pixel rasterization shifts on the `1–2 px` wide yellow poles (`39/40` holdout failures are slight pole grazes). Archived full results are in `experiments/dsps_gpu_rl_amp_slalom_shoot/results/acceptance_egl_hw.json` and `acceptance_llvmpipe_wsl.json`.

### 3.2 Privileged Teacher & Interactive 3D Viewer

```bash
# Privileged teacher verification (CPU MuJoCo, no OpenGL needed)
python experiments/dsps_gpu_rl_amp_slalom_shoot/src/eval_shoot_official.py \
  experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_rl_amp_teacher_final.pt \
  --workers 12 --gen-n 128 --gen-seed 9001 --full

# Real-time 3D MuJoCo viewer (Linux desktop or Windows 11 WSLg; prefix LIBGL_ALWAYS_SOFTWARE=1 if needed on WSLg)
MUJOCO_GL=glfw python experiments/dsps_gpu_rl_amp_slalom_shoot/src/play_dsps_gui.py --mode gen --seed 9001 --idx 0
```

---

## 4. Extension 2: Dribble to Target Zone and Shoot (`Zhu Ruijie, MC65809`)

### 4.1 Standalone CPU Evaluation (Linux & WSL2, `< 30 s`, No GPU or OpenGL)

```bash
python experiments/dribble_target_zone_shoot_gpu_rl/src/evaluate_zone_shoot_student.py \
  --upstream ../master_project_q1_robot_soccer \
  --checkpoint experiments/dribble_target_zone_shoot_gpu_rl/checkpoints/zone_shoot_student_v3_power_stop.pt \
  --split formal40 \
  --output /tmp/tzs_v3_formal40.json
```

- **Primary deployed checkpoint — V3 Power-Stop (`zone_shoot_student_v3_power_stop.pt`, SHA-256 `bed32aaf...`, `1.54 MB`):** `29/40 (72.5%)` formal frontal zone goals (`46/60 = 76.7%` across `all60`), `40/40 (100%)` legal goals, `0/60` falls in Mode A & Mode B, `18/29 (62.1%)` 5-criteria full stationary stops (`0.009 m/s` end speed), and `2.29°` median heading error.
- **V2 Anchor (`zone_shoot_student_final.pt`, SHA-256 `8e01735f...`, `1.54 MB`):** Locked baseline (`40/40` legal goals, `20/40` frontal zone goals, `0/60` falls) retained as the V3 warm-start/anchor reference and for the `reproduce.sh` 810-episode parity check.
- All **V3 Power-Stop** training scripts (`train_vision_student_zone_gpu_v3.py`, `continue_v3.py`), Mode A + Mode B evaluator (`evaluate_vision_student_zone_gpu_v3.py`), Round 1 & Round 2 training logs, `benchmark.json`, `selection.json`, `compliance.json`, 4 per-clip stop-trace audit JSONs, and 4 demo `.mp4` videos are archived under `experiments/dribble_target_zone_shoot_gpu_rl/`.

### 4.2 Automated Unit Test Suite (`124` Tests)

```bash
PYTHONPATH=experiments/dribble_target_zone_shoot_modular/src \
pytest -q experiments/dribble_target_zone_shoot_modular/src/tests
```

Expected: `124 passed, 8 subtests passed`.

---

## 5. Rebuilding All Figures & EN/ZH Reports

```bash
PYTHON_BIN=.venv/bin/python bash reports/src/compile_reports.sh
sha256sum -c SHA256SUMS.txt
```

---

## 6. Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `FileNotFoundError: ...pelvis.STL` | Run `bash scripts/setup_upstream_assets.sh /path/to/master_project_q1_robot_soccer` |
| `GladLoadGL failed` or EGL error on WSL2 | Prefix DSPS with `MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1` and pass `--software-gl` |
| OOM kill on WSL2 during `--workers 16` | Raise `memory=24GB` in `.wslconfig` or pass `--workers 6` |
| Slow CPU eval (`> 5 ms/tick`) | Prefix with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` |
| Blank `mujoco.viewer` window on WSLg | Run with `LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=glfw` |
