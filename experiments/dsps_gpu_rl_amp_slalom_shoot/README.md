# DSPS Final Champion: Phase-Free GPU RL+AMP + Vision DAgger (Slalom → Cut-In → Shot → 2.5 s Stand Hold)

- **Extension:** DSPS (Dribble around poles and take a shot)
- **Author:** Long Yongtu (`MC64648`)
- **Status:** Frozen final champion (`4.17M` params, `1.47 ms/tick` CPU, strictly onboard `25 Hz` `32×32` RGB + `50 Hz` proprioception/IMU)

## Headline Results (Hardware EGL `32×32` Vision Student)

| Benchmark Suite | Full Course Pass | Goals & 2.5 s Stand | Mean Goal Time | Mean Shot Speed |
| :--- | :---: | :---: | :---: | :---: |
| **Official 320 Paired Holdout** | **98.1% (314/320)** | **99.7% (319/320)** | 7.29 s | 3.19 m/s |
| **Unseen 360° Init + Push (`n=128`)** | **86.7% (111/128)** | **93.0% (119/128)** | 9.07 s | 3.11 m/s |
| **Extreme Multi-Push Stress (`n=64`)** | **79.7% (51/64)** | **87.5% (56/64)** | 9.81 s | 3.15 m/s |
| **Frozen Teacher Ceiling (`n=103` Off / `128` 360°)** | **100.0% / 96.9%** | **100.0% / 100.0%** | 7.12 s | 3.21 m/s |

## Quick Commands (See Root `REPRODUCTION_GUIDE.md` for Full Linux & WSL2 Setup)

```bash
# Link upstream Q1 robot STL meshes once
bash scripts/setup_upstream_assets.sh /path/to/master_project_q1_robot_soccer

# Interactive 3D GUI demo (random 360° start + mid-course physical push)
MUJOCO_GL=glfw python experiments/dsps_gpu_rl_amp_slalom_shoot/src/play_dsps_gui.py --mode gen --seed 9001 --idx 0

# Full frozen acceptance (Native Linux NVIDIA EGL)
MUJOCO_GL=egl python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_eval.json --workers 16

# Full frozen acceptance (Windows WSL2 / CPU software EGL)
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_eval_wsl.json --workers 8 --software-gl
```

## Contents

- `checkpoints/dsps_vision_student_final.pt` (`32 MB`, SHA-256 `18df7ae3...`) — Final deployable onboard vision student.
- `checkpoints/dsps_rl_amp_teacher_final.pt` (`15 MB`) — Stage 1 privileged RL+AMP teacher.
- `src/` — Full GPU RL environment (`slalom_shoot_env.py`), training scripts, standalone CPU evaluator (`eval_shoot_official.py`), acceptance suite (`accept_shoot_stage2.py`), interactive GUI (`play_dsps_gui.py`), and `shared_runtime/`.
- `results/` — Complete training curves, hardware EGL & `llvmpipe` Linux/WSL2 acceptance JSONs, and freeze manifest.
- `videos/` — Three `h264` demonstration videos (official slalom, random 360° + push, backwards yaw + push).
