> This page documents the earlier slalom experiment. See [the current DSPS evaluation](../dsps_gpu_rl_amp_slalom_shoot/README.md). The two slalom initializers are supplied in `checkpoints/`.

# DSPS Intermediate Milestone: Phase-Free GPU RL+AMP Slalom

- **Extension:** DSPS (Dribble around poles and take a shot)
- **Author:** Long Yongtu (`MC64648`)
- **Role in Progression:** Eliminates the fixed nominal phase clock via GPU-parallel PPO + Adversarial Motion Priors (`8,192` CUDA-Graph envs in `mujoco-warp`), raising frozen 320-case holdout pass rate from `49.7%` to **`99.4%` (`318/320`)** and unlocking **`89.1%` (`114/128`)** unseen `360°` slalom with purely onboard `32×32` vision + IMU.

## Contents

- `src/slalom_env.py` — 500 Hz speed-torque PD Warp kernel + 3-pole phase-free GPU RL environment.
- `src/amp_bank.py`, `src/teacher_model.py`, `src/train_teacher_rl.py` — 20D foot/pelvis AMP discriminator and asymmetric actor-critic PPO teacher (`305D` actor / `329D` critic).
- `src/vision_student.py`, `src/train_vision_student.py`, `src/accept_stage2.py`, `src/eval_official.py` — Stage 2 CoordFlow + Spatial Soft-Argmax + 2-layer GRU vision student (`4.16M` params, `1.31 ms/tick` CPU).
- `plant/` — Pre-compiled MuJoCo XMLs (`field-imu.xml`, `field.xml`) and reference motion clips (`references/*.npz`).
- `results/` — Complete training curves (`teacher_train_log.jsonl`, `student_dagger_log.jsonl`) and frozen acceptance JSONs (`acceptance_vision_egl.json`, `acceptance_vision_llvmpipe.json`).

## Warm-Start Role

The converged Stage 1 Slalom-only RL+AMP teacher serves as the warm-start initialization for the full 5-stage **DSPS (Slalom + Cut-In + Goal Shot + 2.5 s Balance Hold)** policy in `experiments/dsps_gpu_rl_amp_slalom_shoot/`.
