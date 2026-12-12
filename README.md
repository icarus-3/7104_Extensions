# Q1 Soccer · Two humanoid control experiments

[Showcase](https://icarus-3.github.io/7104_Extensions/) · [中文说明](README_zh.md) · [Reproduction guide](REPRODUCTION_GUIDE.md) · [Download the offline ZIP](https://github.com/icarus-3/7104_Extensions/releases/download/v1.0.0/7104-Q1-offline.zip)

**Windows 11 with WSL 2** — Extract the entire offline ZIP, then double-click **`RUN_WINDOWS.cmd`**.

**Ubuntu 24.04 x86-64** — From the extracted folder or a clone, run **`bash reproduce.sh`**.

Use Ubuntu 24.04, Python 3.12 and Mesa EGL on both platforms. The offline ZIP includes the Linux Python wheels, robot assets, three evaluation checkpoints, two training initializers and CJK fonts. Git clones download the pinned wheels on first use. See [START_HERE.txt](START_HERE.txt) for system packages. No CUDA, external course checkout or extra model download is required for evaluation.

The default run checks file hashes, creates a temporary environment, runs **107 tests and 8 subtests**, simulates **810 episodes** and compiles four PDFs. Open `runs/<run>/SUMMARY.txt`, `STATUS.txt` and `comparison.json`. Each run keeps separate outputs. Page 3 gives measured results, page 4 preserves earlier comparisons. The original demonstration videos are illustrative.

## Reference measurements

The software reference used MuJoCo 3.17.0, PyTorch 2.9.0+cpu, NumPy 2.5.5 and Mesa 25.2.8 llvmpipe on Ubuntu 24.04.3 under WSL 2. Renderer, CPU kernels and library versions can affect a closed-loop trajectory.

| Policy | Episodes | Result | Papers |
| --- | ---: | --- | --- |
| **DSPS** · Long Yongtu (MC64648) | 519 student | 280/320 registered full passes, 299/320 goals with hold, 7/7 regression, 93/128 random starts, 40/64 single strong pushes | [English](reports/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf) · [中文](reports/DSPS_Technical_Report_Long_Yongtu_MC64648_zh.pdf) |
| DSPS privileged teacher | 231 | 103/103 primary + regression and 128/128 random starts (seed 9001) | [Episode data](reproduce/reference/teacher.jsonl) |
| **Receive & Shoot** · Zhu Ruijie (MC65809) | 60 student | 40/40 formal goals, 39/40 entries, 20/40 strict successes and 1/40 falls. Including development, 31/60 strict and 1/60 falls | [English](reports/Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf) · [中文](reports/Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809_zh.pdf) |

* DSPS historically used the primary 96 for validation. The other registered cases give 195/224. The original NVIDIA EGL 314/320 is an [archived measurement](experiments/dsps_gpu_rl_amp_slalom_shoot/results/acceptance_egl_hw.json). The software reference matches the original WSL subset on all recorded score fields.
* Receive & Shoot starts from a stationary ball in the final zone-control task. Its public reset protocol yields 12/20 original, 8/20 held and 11/20 development strict successes. The earlier moving-pass task and the original V2 handoff are separate records.
* The supplied workflow evaluates frozen models. The optional [DSPS training entry point](scripts/train_dsps.sh) uses development cases. The original V2 training harness, hardware-dependent scores and earlier ablations are outside this replay.

[Per-episode inputs and decisions](reproduce/reference/) · [Recounting and comparison](reproduce/aggregate.py) · [Third-party sources](reproduce/SOURCES.md) · [File checksums](SHA256SUMS.txt)
