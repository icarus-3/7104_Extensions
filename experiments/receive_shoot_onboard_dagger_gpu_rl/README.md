# Receive & Shoot Track B (Final Champion): Policy-Anchored GPU RL & Onboard Vision DAgger

- **Extension:** Receive & Shoot (Controlled Target-Zone Reception & Frontal Shooting)
- **Author:** Zhu Ruijie (`MC65809`)
- **Status:** Frozen final single-network champion (`RouteStudent`, `401,238` params, `1.61 MB`, `< 0.3 ms/tick` CPU, 100% native `25°` onboard camera, zero state machine, zero simulator modifications)

## Headline Results (Unmodified `q1_soccer.xml` & `Q1.yaml`)

| Split | Controlled Entries | Legal Goals | Strict Standard Frontal In-Zone Goals | Falls | Median Frontal Heading Error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Formal Original (`1890000–1890019`)** | 17/20 (85%) | **20/20 (100%)** | 8/20 (40%) | **0/20** | 4.65° |
| **Formal Held-Out (`1891000–1891019`)** | 17/20 (85%) | **20/20 (100%)** | **12/20 (60%)** | **0/20** | 2.82° |
| **Formal 40 Total** | **34/40 (85.0%)** | **40/40 (100.0%)** | **20/40 (50.0%)** | **0/40** | **4.47°** |
| **Development (`1892000–1892019`)** | 18/20 (90%) | **20/20 (100%)** | 13/20 (65%) | **0/20** | 3.89° |
| **Pooled All 60 Seeds** | **52/60 (86.7%)** | **60/60 (100.0%)** | **33/60 (55.0%)** | **0/60** | **4.47°** |

## Quick Standalone CPU Verification (Linux & WSL2, `< 30 s`, No GPU Required)

```bash
python experiments/receive_shoot_onboard_dagger_gpu_rl/src/evaluate_zone_shoot_student.py \
  --upstream /path/to/master_project_q1_robot_soccer \
  --ckpt experiments/receive_shoot_onboard_dagger_gpu_rl/checkpoints/zone_shoot_student_final.pt \
  --split formal40 \
  --out /tmp/zone_shoot_formal40.json
```

## Contents

- `checkpoints/zone_shoot_student_final.pt` (`1.61 MB`, SHA-256 `8e01735f...`) — Frozen V2 `RouteStudent` (`16×79 = 1,264D → 256 (LN+SiLU) → 192 → 128 → 22D`).
- `src/route_student.py` — Clean standalone PyTorch `RouteStudent` definition & checkpoint loader.
- `src/evaluate_zone_shoot_student.py` — Standalone CPU MuJoCo evaluator running directly against unmodified `MohismLab/master_project_q1_robot_soccer`.
- `results/` — Complete training log (`gpu_rl_v2_training.jsonl`, 700 updates / 22.94M transitions in 16.4 min), 15-variant comparison (`benchmark_table.md`), checkpoint selection audit (`checkpoint_selection.json`), SHA-256 asset lock (`compliance_audit.json`), and unit-test summary (`124 passed`).
- `videos/` — Three `h264` demonstration clips (`original 1890000`, `held-out 1891011`, `held-out 1891019`).
