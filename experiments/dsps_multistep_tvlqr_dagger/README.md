# DSPS Stage 1–3 Baseline: Multi-Step TV-LQR & Optical-Flow DAgger

- **Extension:** DSPS (Dribble around poles and take a shot)
- **Author:** Long Yongtu (`MC64648`)
- **Role in Progression:** Frozen 320-case paired perturbation benchmark registration, multi-step TV-LQR + Neural-LQG teacher recovery (`30.3%`, `97/320`), and optical-flow DAgger ensemble distillation (`49.7%`, `159/320`).

## Contents

- `src/register_v2.py` — Constructs the frozen 320-case paired disturbance manifest (early/mid/late pelvis & ball impulses, multi-axis & high-impulse splits).
- `src/referee_v2.py` — Physical 3-pole slalom referee (`post-pole3-finish-v2`).
- `src/teacher_v2.py`, `src/student_v4.py`, `src/dagger_v2.py` — Multi-step TV-LQR trajectory optimization, CoordConv optical-flow residual architecture, and iterative DAgger.
- `src/fast_runtime.py`, `src/accept_v2.py`, `src/bench_speedup.py` — `CAMERA_INTERVAL=2` feature caching and persistent fork-CoW worker pools (`3.5–8.5×` speedup).
- `results/registration_holdout_320.json` — Frozen 320-case evaluation manifest shared across all DSPS methods.
- `results/nominal_reference.npz` — Nominal open-loop course reference trajectory (`qpos_ref`, `qvel_ref`, `motor_ref`).
- `results/acceptance_8arm_summary.json` — Complete 8-arm paired evaluation comparison (`0.0% → 49.7%`).

## Key Findings

While replacing single-window recovery (`0.0%`) with multi-step TV-LQR + optical-flow DAgger lifted paired holdout pass rates to **`49.7%` (`159/320`)**, anchoring residuals to a fixed nominal phase clock fundamentally failed under strong impulses and non-nominal initializations (`0%` on unseen `360°` spawns). This directly motivated the phase-free GPU-parallel RL+AMP framework in `experiments/dsps_gpu_rl_amp_slalom/` and `experiments/dsps_gpu_rl_amp_slalom_shoot/`.
