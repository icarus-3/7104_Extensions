# Receive & Shoot · RouteStudent

Zhu Ruijie (MC65809)

Run `bash reproduce.sh` at the repository root. [Guide](../../REPRODUCTION_GUIDE.md) · [All 60 episodes](../../reproduce/reference/receive.json) · [Technical paper](../../reports/Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf)

The final frozen policy starts behind a stationary ball. It uses the newest 16 frames from the causal 50×79 history. The public reset keeps the camera delay sampled at construction and uses a new noise stream per seed. The formal set comprises original and held. Development seeds were used for model selection.

| Split | Entry | Goal | Strict frontal zone goal | Fall |
| --- | ---: | ---: | ---: | ---: |
| Original | 19/20 | 20/20 | 12/20 | 1/20 |
| Held | 20/20 | 20/20 | 8/20 | 0/20 |
| Formal | 39/40 | 40/40 | 20/40 | 1/40 |
| Development | 19/20 | 20/20 | 11/20 | 0/20 |

The public script `src/evaluate_zone_shoot_student.py` accepts `--split all60` and `--output FILE`. The defaults use bundled course assets and frozen weights. `--ckpt` and `--out` remain aliases. A goal and a fall can both occur in one episode, as seen in seed 1890009.

The `results/` directory contains handoff material. Its test transcript and original scores use an earlier workspace. The complete V2 training and scoring harness was unavailable. The report states the discrepancy and uses only the public evaluation for its measured results.
