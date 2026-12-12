# DSPS: Phase-Free GPU RL+AMP + Vision DAgger (Slalom → Cut-In → Shot → 2.5 s Stand Hold)

- **Task:** DSPS (Dribble around poles and take a shot)
- **Author:** Long Yongtu (`MC64648`)
- **Model:** Frozen onboard visual-inertial GRU (`4.17M` params, `1.47 ms/tick` single-thread CPU, `25 Hz` `32×32` RGB + `50 Hz` proprioception/IMU, zero privileged state, zero fixed phase clock)

## Verified Benchmark Results (Both Renderers)

| Benchmark Suite | Native Linux NVIDIA EGL *(Training Renderer)* | Windows WSL2 Mesa `llvmpipe` *(Zero-Shot Software EGL)* | Privileged Teacher *(CPU Physics Ceiling)* |
| :--- | :---: | :---: | :---: |
| **Regression (`n=7`)** | **7/7 (100.0%)** | **7/7 (100.0%)** | 7/7 (100.0%) |
| **Official 320 Paired Holdout** | **314/320 (98.1%)** · CI `[96.0%, 99.1%]` | **280/320 (87.5%)** · CI `[83.4%, 90.7%]` | 103/103 (100.0%) |
| — Goals & 2.5 s Stand (`n=320`) | **319/320 (99.7%)** · `3.19 m/s` | **299/320 (93.4%)** · `3.10 m/s` | 103/103 (100.0%) |
| **Unseen 360° Init + Push (`n=128`)** | **111/128 (86.7%)** · CI `[79.8%, 91.5%]` | **93/128 (72.7%)** · CI `[64.4%, 79.6%]` | 124/128 (96.9%) / 128/128* |
| **Extreme Multi-Push Stress (`n=64`)** | **51/64 (79.7%)** · CI `[68.3%, 87.7%]` | **40/64 (62.5%)** · CI `[50.3%, 73.3%]` | — |

*\*Teacher achieves `128/128` goals + `2.5 s` upright stand holds and `124/128` (`128/128` under `force > 0.05 N` contact filter) clean passes.*  
**Cross-renderer note:** Physics and the privileged teacher are identical across Linux and WSL2. The `-10.6 pp` gap (`314/320 → 280/320`) under Mesa `llvmpipe` stems from `32×32` `4×` MSAA sub-pixel rasterization shifts on thin (`1–2 px`) yellow poles (`39/40` holdout failures are pole grazes).

## Quick Commands (See Root `REPRODUCTION_GUIDE.md` for Full Setup)

```bash
# Link upstream Q1 robot STL meshes once
bash scripts/setup_upstream_assets.sh /path/to/master_project_q1_robot_soccer

# Interactive 3D GUI demo (random 360° start + mid-course physical push)
MUJOCO_GL=glfw python experiments/dsps_gpu_rl_amp_slalom_shoot/src/play_dsps_gui.py --mode gen --seed 9001 --idx 0

# Full 320+128+64 acceptance (Native Linux NVIDIA hardware EGL -> reproduces 98.1%)
MUJOCO_GL=egl python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_eval_egl.json --workers 16

# Full 320+128+64 acceptance (Windows WSL2 / CPU Mesa llvmpipe -> reproduces 87.5%)
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 python experiments/dsps_gpu_rl_amp_slalom_shoot/src/accept_shoot_stage2.py \
  --ckpt experiments/dsps_gpu_rl_amp_slalom_shoot/checkpoints/dsps_vision_student_final.pt \
  --out /tmp/dsps_eval_wsl.json --workers 8 --software-gl
```

## Contents

- `checkpoints/dsps_vision_student_final.pt` (`32 MB`, SHA-256 `18df7ae3...`) — Frozen deployable onboard vision student.
- `checkpoints/dsps_rl_amp_teacher_final.pt` (`15 MB`) — Stage 1 privileged RL+AMP teacher.
- `src/` — GPU RL environment (`slalom_shoot_env.py`), training scripts, standalone CPU evaluator (`eval_shoot_official.py`), acceptance suite (`accept_shoot_stage2.py`), interactive GUI (`play_dsps_gui.py`), and `shared_runtime/`.
- `results/` — Training logs, hardware NVIDIA EGL (`acceptance_egl_hw.json`) and full-suite WSL2 Mesa `llvmpipe` (`acceptance_llvmpipe_wsl.json`) results, and freeze manifest.
- `videos/` — Three `h264` demonstration clips (official slalom, random 360° + push, backwards yaw + push).
