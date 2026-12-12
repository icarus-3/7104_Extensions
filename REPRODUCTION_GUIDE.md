# Reproduction Guide (Native Linux & Windows WSL2)

End-to-end instructions to reproduce evaluation, automated tests, deterministic report compilation, interactive MuJoCo visualization, and optional GPU RL training for both independent Humanoid Q1 extensions:

1. **DSPS (Dribble around poles and take a shot)** — *Long Yongtu (`MC64648`)*
2. **Dribble to Target Zone and Shoot (V3 Power-Stop)** — *Zhu Ruijie (`MC65809`)*

All required Q1 robot `.STL` meshes, textures, motion clips, and unmodified `q1_soccer.xml` / `Q1.yaml` assets from [`MohismLab/master_project_q1_robot_soccer`](https://github.com/MohismLab/master_project_q1_robot_soccer) are bundled and SHA-256 verified inside this repository (`bash scripts/setup_upstream_assets.sh` links them directly without needing a separate clone).

---

## 1. Recommended: One-Command Locked Reproduction (`bash reproduce.sh`)

On **Ubuntu 24.04 x86-64** (native Linux or Windows 11 WSL2), `bash reproduce.sh` performs a completely isolated, zero-global-install verification using SHA-256-locked Python 3.12 wheels (`reproduce/wheels.json`: `torch==2.9.0+cpu`, `mujoco==3.17.0`, `matplotlib==3.11.2`, `typst==0.15.2`, cached locally in `.q1-cache/`):

```bash
# One-time Ubuntu 24.04 system prerequisites
sudo apt-get update && sudo apt-get install -y \
  git python3.12 python3.12-venv libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri

git clone https://github.com/icarus-3/7104_Extensions.git
cd 7104_Extensions

# Full 870-episode verification + 107 tests + 4/4 bit-identical EN/ZH PDFs
bash reproduce.sh
```

- **What `bash reproduce.sh` verifies (870 episodes + 107 tests + 4 PDFs):**
  1. `SHA256SUMS.txt` integrity across every tracked file.
  2. `107 passed, 8 subtests passed` (`100` modular unit tests + `7` release parity tests) + Mesa `llvmpipe` EGL preflight.
  3. **Dribble to Target Zone and Shoot (120 episodes, Mode A & Mode B):**
     - **V3 Power-Stop** (`60` seeds): `29/40 (72.5%)` formal / `46/60 (76.7%)` all frontal zone goals, `60/60` legal goals, `0/60` falls (Mode A & B), `18/29 (62.1%)` Mode-B full stops (`0.009 m/s` end speed), `2.29°` heading, `1.52 m/s` median (`2.24 m/s` peak) shot speed.
     - **V2 Anchor** (`60` seeds): `20/40 (50.0%)` formal / `33/60 (55.0%)` all frontal zone goals, `60/60` legal goals, `0/60` falls, `0/20 (0.0%)` Mode-B stops (`0.212 m/s` end speed).
  4. **DSPS (750 episodes):** `231` privileged teacher (`103/103` official, `128/128` unseen `360°`) + `519` onboard vision student under Mesa `llvmpipe` (`7/7` regression, `280/320 = 87.5%` holdout, `93/128 = 72.7%` unseen `360°`, `40/64 = 62.5%` stress).
  5. Deterministic report rebuild using bundled `reproduce/fonts` (`Noto Sans CJK SC`) checking **`Bit-identical PDFs: 4/4`** (`5/5/4/4` pages).
- **Fast modes:**
  - `bash reproduce.sh --check` — runs `SHA256SUMS`, all `107` tests, and EGL preflight (~25 s).
  - `bash reproduce.sh --rebuild` — rebuilds all 4 EN/ZH PDFs from `reproduce/reference/` and verifies `4/4` bit-identical hashes (~15 s).
  - `bash reproduce.sh --workers 4` — lowers worker concurrency on machines with `< 16 GB` RAM.
- **Note on Offline Release `v1.0.0`:** The offline ZIP attached to GitHub Release `v1.0.0` reflects an earlier V2-only (`3b2d4f6`, 810-episode) snapshot. Clone `main` and run `bash reproduce.sh` for the current 870-episode V3 Power-Stop suite.

---

## 2. System Requirements & Manual Locked Environment

| Requirement | Native Linux (Ubuntu 24.04) | Windows 11 + WSL2 (Ubuntu 24.04) |
| :--- | :--- | :--- |
| **Python** | `3.12` (exact lock in `reproduce/requirements.txt`) | `3.12` inside WSL2 |
| **CPU & RAM (Eval)** | `>= 8` cores, `>= 16 GB` RAM | `>= 8` cores, `>= 16 GB` via `.wslconfig` |
| **OpenGL / GPU (Eval)** | NVIDIA EGL (`MUJOCO_GL=egl`, reproduces `314/320`) | Mesa `llvmpipe` software EGL (reproduces `280/320`) |
| **GPU (Training)** | NVIDIA GPU `>= 24 GB` VRAM (CUDA 12.x) | NVIDIA GPU + Windows Driver `>= 550` with WSL2 CUDA |

On Windows WSL2, create or update `C:\Users\<YourWindowsUser>\.wslconfig` before high-worker runs, then run `wsl --shutdown`:

```ini
[wsl2]
memory=24GB
processors=16
swap=8GB
```

If you prefer a manual virtualenv instead of `bash reproduce.sh`, **pin the exact package versions in `reproduce/requirements.txt`** (unpinned `pip install torch` can resolve to newer CPU builds such as `2.15+` and cause numerical trajectory drift relative to the verified `torch==2.9.0+cpu` reference):

```bash
sudo apt-get update && sudo apt-get install -y \
  git python3.12 python3.12-venv python3.12-dev \
  libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri libgles2 libglfw3 mesa-utils ffmpeg

git clone https://github.com/icarus-3/7104_Extensions.git
cd 7104_Extensions
bash scripts/setup_upstream_assets.sh

python3.12 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r reproduce/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Optional (only for GPU-parallel RL retraining, not required for evaluation):
# pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu124
# pip install warp-lang mujoco-warp
```

---

## 3. Extension 1: DSPS (`Long Yongtu, MC64648`)

### 3.1 Frozen Vision Student Acceptance (Full 519-Episode Battery)

**Native Linux with NVIDIA Hardware EGL** *(training renderer — expected: `7/7` reg, `314/320 = 98.1%` holdout, `111/128 = 86.7%` unseen `360°`, `51/64 = 79.7%` stress)*:

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_acceptance_egl.json --workers 16
```

**Windows WSL2 / CPU Mesa `llvmpipe`** *(zero-shot software rasterizer — pass `--full` for all 519 episodes: `7/7` reg, `280/320 = 87.5%` holdout, `93/128 = 72.7%` unseen `360°`, `40/64 = 62.5%` stress; omit `--full` to run the quick 55-episode smoke battery)*:

```bash
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe MESA_GL_VERSION_OVERRIDE=4.5 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 \
python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_acceptance_wsl.json --workers 8 --software-gl --full
```

> **Cross-Renderer Note:** MuJoCo physics and the privileged teacher are 100% identical across Linux and WSL2 (`103/103` official, `128/128` unseen `360°`). The `-10.6 pp` difference (`314/320 → 280/320`) under Mesa `llvmpipe` arises from `32×32` `4×` MSAA sub-pixel rasterization shifts on the `1–2 px` wide yellow poles (`39/40` holdout failures are slight pole grazes). Archived full results are in `experiments/dsps_gpu_rl_amp_slalom_shoot/results/acceptance_egl_hw.json` and `reproduce/reference/student.json`.

### 3.2 Privileged Teacher & Interactive 3D Viewer

```bash
# Privileged teacher verification (231 episodes, CPU MuJoCo, no OpenGL needed)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python experiments/dsps_gpu_rl_amp_slalom_shoot/src/eval_shoot_official.py \
  experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_rl_amp_teacher_final.pt \
  --workers 12 --gen-n 128 --gen-seed 9001 --full

# Real-time 3D MuJoCo viewer (Linux desktop or Windows 11 WSLg; prefix LIBGL_ALWAYS_SOFTWARE=1 if needed on WSLg)
MUJOCO_GL=glfw python experiments/dsps_gpu_rl_amp_slalom_shoot/src/play_dsps_gui.py --mode gen --seed 9001 --idx 0
```

---

## 4. Extension 2: Dribble to Target Zone and Shoot (`Zhu Ruijie, MC65809`)

### 4.1 Native Mode A & Mode B CPU Evaluation (Linux & WSL2, `< 20 s`, No GPU or OpenGL)

```bash
# V3 Power-Stop — Formal 40 (29/40 = 72.5% frontal zone goals, 18/29 = 62.1% Mode-B full stops, 0/40 falls)
python experiments/dribble_target_zone_shoot_gpu_rl/src/evaluate_zone_shoot_student.py \
  --checkpoint experiments/dribble_target_zone_shoot_gpu_rl/checkpoints/zone_shoot_student_v3_power_stop.pt \
  --split formal40 --workers 8 --output /tmp/tzs_v3_formal40.json

# V3 Power-Stop — All 60 seeds (46/60 = 76.7% frontal zone goals, 29/46 Mode-B stops, 0/60 falls)
python experiments/dribble_target_zone_shoot_gpu_rl/src/evaluate_zone_shoot_student.py \
  --checkpoint experiments/dribble_target_zone_shoot_gpu_rl/checkpoints/zone_shoot_student_v3_power_stop.pt \
  --split all60 --workers 8 --output /tmp/tzs_v3_all60.json

# V2 Anchor — All 60 seeds (20/40 = 50.0% formal, 33/60 all, 0/20 Mode-B stops, 0/60 falls)
python experiments/dribble_target_zone_shoot_gpu_rl/src/evaluate_zone_shoot_student.py \
  --checkpoint experiments/dribble_target_zone_shoot_gpu_rl/checkpoints/zone_shoot_student_final.pt \
  --split all60 --workers 8 --output /tmp/tzs_v2_all60.json
```

- **Primary deployed checkpoint — V3 Power-Stop (`zone_shoot_student_v3_power_stop.pt`, SHA-256 `bed32aaf...`, `1.54 MB`):** `29/40 (72.5%)` formal frontal zone goals (`46/60 = 76.7%` across `all60`), `60/60 (100%)` legal goals, `0/60` falls in Mode A (`0.42 s`) and Mode B (`1.50 s`), `18/29 (62.1%)` 5-criteria full stationary stops (`0.009 m/s` median end speed), `2.29°` median heading error, and `1.52 m/s` median (`2.24 m/s` peak) scoring shot speed.
- **V2 Anchor (`zone_shoot_student_final.pt`, SHA-256 `8e01735f...`, `1.54 MB`):** Locked baseline (`20/40` formal, `33/60` all, `0/60` falls, `0/20` Mode-B stops) retained as the V3 warm-start/anchor reference and verified automatically in `bash reproduce.sh`.
- All **V3 Power-Stop** training scripts (`train_vision_student_zone_gpu_v3.py`, `continue_v3.py`), Round 1 & Round 2 training logs, `benchmark.json`, `selection.json`, `compliance.json`, 4 per-clip stop-trace audit JSONs, and 4 demo `.mp4` videos are archived under `experiments/dribble_target_zone_shoot_gpu_rl/`.

### 4.2 Automated Test Suite (`107` Repository Tests)

```bash
PYTHONPATH=experiments/dribble_target_zone_shoot_modular/src:experiments/dribble_target_zone_shoot_modular/src/vendor:experiments/dsps_gpu_rl_amp_slalom_shoot/src:experiments/dribble_target_zone_shoot_gpu_rl/src:reproduce \
pytest -q experiments/dribble_target_zone_shoot_modular/src/tests reproduce/tests
```

Expected: `107 passed, 8 subtests passed` (`100` modular unit tests + `7` release parity tests; the archived upstream development log `experiments/dribble_target_zone_shoot_gpu_rl/results/v3_power_stop/pytest-final.txt` records `124 passed, 8 subtests passed`).

---

## 5. Rebuilding All Figures & EN/ZH Reports Deterministically

`compile_reports.sh` compiles using bundled `reproduce/fonts` (`Noto Sans CJK SC`, zero system-font dependency) and writes to `runs/reports/` by default so SHA-256-tracked repository files stay untouched:

```bash
# Safe default build -> runs/reports/ (leaves SHA256SUMS.txt 100% valid)
bash reports/src/compile_reports.sh
sha256sum -c SHA256SUMS.txt

# Or verify 4/4 bit-identical PDFs inside an isolated staging copy:
bash reproduce.sh --rebuild
```

*(Pass `--in-place [summary.json]` to `compile_reports.sh` only if intentionally regenerating the committed PDFs and `docs/assets/` figures.)*

---

## 6. Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `FileNotFoundError: ...pelvis.STL` | Run `bash scripts/setup_upstream_assets.sh` (uses bundled assets automatically) |
| `GladLoadGL failed` or EGL error on WSL2 | Prefix DSPS with `MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe MESA_GL_VERSION_OVERRIDE=4.5` and pass `--software-gl --full` |
| DSPS `--software-gl` ran only 55 episodes | Add `--full` to run all 519 episodes (omitting `--full` runs the 55-episode smoke test) |
| Metric drift vs published reference on CPU | Use `bash reproduce.sh` or install the exact locked versions in `reproduce/requirements.txt` (`torch==2.9.0+cpu`, `mujoco==3.17.0`) |
| OOM kill on WSL2 during `--workers 16` | Raise `memory=24GB` in `.wslconfig` or pass `--workers 6` |
| Blank `mujoco.viewer` window on WSLg | Run with `LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=glfw` |
