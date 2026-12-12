# Dribble to Target Zone and Shoot — Track B: Policy-Anchored GPU RL (`RouteStudent` V2 → V3 Power-Stop)

- **Task:** Dribble to Target Zone and Shoot (运球到指定位置并射门)
- **Author:** Zhu Ruijie (`MC65809`)
- **Model:** Single finite-window MLP (`RouteStudent`, `401,238` params, `1.54 MB`, `< 0.3 ms/tick` CPU, `100%` native `25°` onboard camera `50×79` multi-scale pooled history `8×1 + 6×3 + 2×12 → 16×79`, zero state machine, zero simulator modifications)

## Formal 40 & Pooled 60 Verified Results (Unmodified `q1_soccer.xml` & `Q1.yaml`)

| Policy & Split | Controlled Entries | Legal Goals | Strict Frontal In-Zone Goals | Mode A / B Falls | Median Heading Error | Median / Peak Scoring Speed | Mode B Final Planar Speed | Mode B 5-Criteria Full Stop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V2 Anchor — Formal 40** | 34/40 (85.0%) | **40/40 (100%)** | 20/40 (50.0%) | **0 / 0** | 4.47° | 1.24 / 2.07 m/s | 0.212 m/s | 0/20 (0.0%) |
| **V3 Power-Stop — Original (`1890000–1890019`)** | 15/20 (75.0%) | **20/20 (100%)** | **14/20 (70.0%)** | **0 / 0** | 3.13° | 1.53 / 2.12 m/s | 0.018 m/s | 8/14 (57.1%) |
| **V3 Power-Stop — Held-Out (`1891000–1891019`)** | 16/20 (80.0%) | **20/20 (100%)** | **15/20 (75.0%)** | **0 / 0** | **1.99°** | 1.52 / **2.24 m/s** | **0.003 m/s** | **10/15 (66.7%)** |
| **V3 Power-Stop — Formal 40 Total** | 31/40 (77.5%) | **40/40 (100%)** | **29/40 (72.5%)** | **0 / 0** | **2.29°** | **1.52 / 2.24 m/s** | **0.009 m/s** | **18/29 (62.1%)** |
| **V3 Power-Stop — Dev (`1892000–1892019`)** | 18/20 (90.0%) | **20/20 (100%)** | **17/20 (85.0%)** | **0 / 0** | 1.51° | 1.59 / 2.49 m/s | 0.007 m/s | 11/17 (64.7%) |
| **V3 Power-Stop — Pooled All 60 Seeds** | 49/60 (81.7%) | **60/60 (100%)** | **46/60 (76.7%)** | **0 / 0** | — | — | — | **29/46 (63.0%)** |

- **Mode A (`0.42 s`):** Standard upright post-goal check (matches V2).
- **Mode B (`1.50 s`):** Full closed-loop native network braking after goal; counts as a full stationary stop only when the final `20` consecutive frames (`0.40 s`) simultaneously satisfy uprightness `> 0.88`, base height `> 0.34 m`, planar speed `< 0.12 m/s`, yaw rate `< 0.25 rad/s`, and mean joint angular velocity `< 0.45 rad/s` (median stop time `1.671 s`).
- **Compliance:** `88` protected upstream files SHA-256 unchanged; `107 passed, 8 subtests passed` in this repository (`100` modular unit tests + `7` release parity tests; `124 passed, 8 subtests passed` in archived upstream development log `results/v3_power_stop/pytest-final.txt`).

## Quick Standalone CPU Verification (Linux & WSL2, `< 30 s`, No GPU Required)

```bash
bash scripts/setup_upstream_assets.sh
python experiments/dribble_target_zone_shoot_gpu_rl/src/evaluate_zone_shoot_student.py \
  --checkpoint experiments/dribble_target_zone_shoot_gpu_rl/checkpoints/zone_shoot_student_v3_power_stop.pt \
  --split formal40 --workers 8 \
  --output /tmp/zone_shoot_v3_formal40.json
```

Pass `--split all60` to evaluate all 60 seeds (`46/60 = 76.7%`, Mode A & Mode B dual protocol). Use `--checkpoint .../zone_shoot_student_final.pt` to reproduce the V2 anchor (`20/40 = 50.0%` formal, `33/60` all, `0/20` Mode-B stops). Both V3 and V2 (120 episodes total) are also verified automatically by `bash reproduce.sh`.

- **Primary deployed checkpoint:** `checkpoints/zone_shoot_student_v3_power_stop.pt` (SHA-256 `bed32aafe4c04a5a7b91e436371a251a6fcd34a39a813ed75dbe97534780d7a8`, `1.54 MB`, `401,238` params).
- **V2 Anchor checkpoint:** `checkpoints/zone_shoot_student_final.pt` (SHA-256 `8e01735f0286e6602e6ddfdb4c2c9750d31818d48406c982516b9ed0e3294af1`, retained as V3 warm-start/anchor reference).
- **V3 Power-Stop artifacts:** Training scripts (`train_vision_student_zone_gpu_v3.py`, `continue_v3.py`), Mode A/B evaluator (`evaluate_vision_student_zone_gpu_v3.py`), Round 1/2 training logs, `benchmark.json`, `selection.json`, `compliance.json`, 4 per-clip stop-trace audit JSONs, `v3_replay_qa.png`, and all 4 H.264 demo videos (`videos/v3_*.mp4`) are included in this directory.
