# DSPS · Slalom, shooting and recovery

Long Yongtu (MC64648)

From the repository root run `bash reproduce.sh`. [Instructions](../../REPRODUCTION_GUIDE.md) · [Episode records](../../reproduce/reference/) · [Technical paper](../../reports/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf)

The frozen vision student scores **280/320** registered passes, 299/320 goals with hold, 7/7 regression passes, 93/128 random starts and 40/64 single strong pushes in the Mesa CPU reference. The remaining 224 registered cases after excluding the validation-exposed primary set give 195/224. The privileged teacher is evaluated separately on 103 and 128 cases.

* `src/accept_shoot_stage2.py` supports `--software-gl --full` for all 519 episodes. With `--software-gl` alone it preserves the original 55-episode sample. The output records the actual renderer.
* `src/eval_shoot_official.py` specifies the planar benchmark, 2.50 s goal-hold target with 0.05 s tolerance, and final x cutoff at 6.85 m. The training objectives and contact-chain diagnostics are separate.
* `checkpoints/` contains the frozen evaluation models. `results/` is the historical archive, including the NVIDIA EGL 314/320 run. The archived source hashes refer to the training workspace. Use the root SHA256SUMS.txt to verify this implementation.
* Optional CUDA training is described in the root guide. New checkpoint selection uses development cases.
