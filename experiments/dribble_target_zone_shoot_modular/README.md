# Dribble to Target Zone and Shoot — Track A: Modular Waypoint Pipeline & Recovery

- **Task:** Dribble to Target Zone and Shoot (运球到指定位置并射门)
- **Author:** Zhu Ruijie (`MC65809`)
- **Role in Progression:** Root-cause physical diagnosis of unmodified `q1_soccer.xml` (near-zero rolling friction `-4×10⁻⁶` to `-9×10⁻⁶ m/s²`), modular `RUN → RECEIVE → ALIGN → SHOOT → POST_KICK_RECOVER` pipeline, landing-aware post-kick braking (`1/5–2/5 → 4/5` standing goals), and `100` modular unit tests (`107` total repository tests including `7` release parity checks; `124` in the archived upstream development log).

## Contents

- `src/q1_task/` — Modular task gates, `ReceivePolicy` (PPO 12D leg residual), `ShotAlignment` (segmented radial orbit `0.68–0.90 m`), `ShotDDPG` (2D rolling-shot residual), and `LandingGate` post-kick recovery.
- `src/q1_train/` — PPO and DDPG training entrypoints for modular reception and rolling-ball shooting.
- `src/tools/` — Evaluation runners, `stage_drill.py` (5-seed paired waypoint drill), rolling-friction diagnostics, and kick-envelope measurement tools.
- `src/tests/` — Modular automated test suite (`100 passed, 8 subtests passed`; `107 passed, 8 subtests passed` with `reproduce/tests`).
- `results/` — All modular ablation JSONs (`isolated_landing_ablation.json`, `ablation_shot_mix.json`, `ablation_alignment_segments.json`, `expert_kick_envelope.json`, `final_comparison.json`, `bc_baseline.md`).

## Quick Verification (Linux & WSL2)

```bash
bash scripts/setup_upstream_assets.sh
PYTHONPATH=experiments/dribble_target_zone_shoot_modular/src:experiments/dribble_target_zone_shoot_modular/src/vendor:experiments/dribble_target_zone_shoot_gpu_rl/src \
pytest -q experiments/dribble_target_zone_shoot_modular/src/tests
```
