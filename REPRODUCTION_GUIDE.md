# Replaying the Q1 Soccer reports

[中文快速开始](README_zh.md) · [Offline bundle](https://github.com/icarus-3/7104_Extensions/releases/download/v1.0.0/7104-Q1-offline.zip) · [Showcase](https://icarus-3.github.io/7104_Extensions/)

## 1. Prepare the host once

Use Ubuntu 24.04 x86-64 on Linux or Windows 11 with WSL 2. The reference machine used an AMD Ryzen 9 9950X3D, 24 GiB allocated to WSL, Ubuntu 24.04.3, Python 3.12.3, Mesa 25.2.8 and LLVM 20.1.2. The default workload uses up to 16 CPU workers and one rendering thread per worker. Leave at least 5 GB free in the Linux temporary filesystem. No GUI or CUDA device is required.

On a Windows machine without Ubuntu, use an administrator PowerShell window to install it once. Restart if prompted and finish Ubuntu user setup. On a configured machine, skip this step.

```powershell
wsl --install -d Ubuntu-24.04
```

If any system dependencies are missing, run these commands once inside Ubuntu. This setup step needs Internet access. The evaluation launcher does not install system packages or invoke sudo.

```bash
sudo apt-get update
sudo apt-get install -y python3.12 python3.12-venv libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri
```

## 2. Run the experiment

Extract the entire **7104-Q1-offline.zip** file. A short local Windows path such as `C:\Q1` avoids long path limits. Double-click **RUN_WINDOWS.cmd** in the extracted folder. The launcher checks for the Ubuntu and Ubuntu-24.04 distribution names. For custom names, enter that distribution and run the Linux command from the extracted folder.

```bash
bash reproduce.sh
```

The source-only alternative uses the same command and downloads 36 hash-locked wheels from PyPI and PyTorch on the first run. The automatically generated GitHub source archives do not contain the wheel bundle.

```bash
git clone --branch v1.0.0 --depth 1 https://github.com/icarus-3/7104_Extensions.git
cd 7104_Extensions
bash reproduce.sh
```

The script stages the files listed in `SHA256SUMS.txt` into a new Linux temporary directory. This keeps relative XML links and symlinks off the Windows filesystem. It checks the SHA-256 hashes before loading checkpoints, creates an isolated Python environment and uses the wheel paths and hashes in `reproduce/wheels.json`. Numeric libraries use one thread per rollout. The CPU path imports no Warp packages. All 810 episodes are re-simulated in the default mode. The reports read the freshly recomputed summary. The original PDFs and reference logs remain intact.

| Command inside Ubuntu | Purpose |
| --- | --- |
| `bash reproduce.sh` | Complete evaluation, comparison, plots and four papers |
| `bash reproduce.sh --workers 4` | Same episodes with fewer simultaneous workers |
| `bash reproduce.sh --check` | Hash, dependency, test and EGL checks only |
| `bash reproduce.sh --rebuild` | Recount the saved reference episodes and compile the reports only |
| `sha256sum --quiet -c SHA256SUMS.txt` | Verify tracked source, data, weights and published artifacts |

## 3. Read the results

Open the latest folder in `runs/`. The console also prints the exact location. The full reference run takes several minutes on the test workstation. For a slower CPU, allow longer between progress messages.

| Output | Use |
| --- | --- |
| `STATUS.txt` and `SUMMARY.txt` | Completion state and per-suite counts |
| `student.jsonl`, `teacher.jsonl` and `receive.json` | Conditions, seeds and individual decisions |
| `student.json`, `teacher.json` | Runtime summaries including actual graphics information for the student |
| `summary.json` | Counts recomputed from the episode records, confidence intervals and continuous statistics |
| `comparison.json` | Changed Boolean decisions, differing records including numeric measurements, and agreement of report metrics |
| `tests.xml`, `run.log`, `environment.json` | Executed tests, build diagnostics and versions |
| Four PDFs, `figures/`, `pdf_hashes.json` | The two papers in English and Chinese, all figures and a separate byte-level PDF check |

**Exit codes.** A full run exits 0 when each case has the expected input and decision flags and the displayed aggregate metrics match. Code 2 after a complete evaluation indicates differences. Input inconsistencies, missing episodes and failed tests abort the run. The comparison excludes machine-dependent throughput and latency. Continuous per-case differences are listed even if the rounded statistics match. Document hashes are reported separately. Successful check-only and rebuild-only commands also exit 0 and explicitly identify their limited scope.

## 4. How the measurements are defined

**DSPS.** The public student receives 32×32 RGB, inertial and joint observations. The evaluation runs MuJoCo 3.17.0, PyTorch 2.9.0+cpu, NumPy 2.5.5 and Mesa llvmpipe. The student suites contain 7 regression, 96 primary, 96 historical, 96 multi-axis, 32 high-impulse, 128 random-start (seed 9999) and 64 single-push stress (seed 7777) episodes. The 55-case WSL comparison reuses the 7 regression cases, every fourth primary case and the first 24 random starts. The 320 registered cases are the four groups of 96, 96, 96 and 32. Original training evaluated the primary group during model selection. The other 224 are shown separately. Training provided here selects on development cases. The privileged teacher uses regression + primary and 128 generated cases with seed 9001.

A pass uses the actual planar goal rule in `score_slalom_shoot_trace`, three gate checks, no pole hit, no fall, at least 2.45 s for the nominal 2.50 s hold, and final robot x below 6.85 m. Neither ball height nor the diagnostic P1/P2 contact chain gates a full pass. The original NVIDIA EGL score of 314/320 and historic teacher log of 124/128 describe separate runs. Their original workspaces are not needed to run the CPU reference.

**Receive & Shoot.** Original, held and development each contain 20 seeds beginning at 1890000, 1891000 and 1892000. Only original + held count toward the formal 40. The standalone reset samples delay once at initialization and uses separate layout and noise streams per seed. The native 25° ball feature is delayed by six control frames on this reference. A continuous control interval must precede entry. The referee checks arm contact and whole-ball crossings on the unmodified scene. Post-goal balance is counted separately. Strict success requires the last qualifying kick to start inside the zone after entry, absolute heading error below 0.45 rad, a legal goal, and a 0.42 s recovery with no height-triggered fall. The earlier moving-pass benchmark and the original V2 summary use separate protocols.

**Cross-machine variation.** The wheel lock constrains Python libraries. It cannot fix CPU instruction choices, the host's graphics stack or driver arithmetic. If results differ, compare the real renderer and Mesa version in `student.json`, installed versions in `environment.json` and individual cases in `comparison.json`. Keep the measured data. Earlier reports and demonstrations are available at [the pre-revision commit](https://github.com/icarus-3/7104_Extensions/tree/041d9eaa752a072570c7a76b33ee6e006f97da57).

## 5. Troubleshooting

* On an EGL error, check the host packages above and ensure that the distribution is Ubuntu 24.04 x86-64. The software path requests llvmpipe and checks the actual OpenGL renderer before launching the pool.
* A checksum error usually means an incomplete extraction or an edited file. Extract again to a new directory. Keep line endings intact. Files under `runs/` are never inputs.
* On first-run network errors with a source checkout, download the offline release. A partially populated `offline/wheels` directory fails closed.
* If WSL runs out of memory use `bash reproduce.sh --workers 2`. If Windows reports that a distribution is missing, run `wsl -l -v` and use the command in that Ubuntu shell.
* Check-only mode skips the full simulations. Rebuild-only mode uses saved episode records. Neither mode validates the policies by itself.

## 6. Optional DSPS training

The included GPU code trains a new model from the two supplied slalom initializers. It is separate from the graded CPU workflow. The small smoke run uses one PPO update on 16 environments, then one four-episode student update from the packaged final teacher and development evaluation. The larger command uses 8,192 environments, 900 iterations, five student rounds and three refinement rounds. It can require substantial VRAM and time. It writes to a fresh directory in `runs/`. Hardware, randomness and the corrected validation split can change learned weights.

The tested GPU runtime used Python 3.11, PyTorch 2.9.0+cu128, NumPy 2.4.6, MuJoCo and MuJoCo Warp 3.17.0 and Warp 1.18.0. Use a separate CUDA environment with compatible NVIDIA drivers. Run these from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.4.6 mujoco==3.17.0 mujoco-warp==3.17.0 warp-lang==1.18.0 scipy PyOpenGL pyyaml
SOFTWARE_GL=1 bash scripts/train_dsps.sh smoke
```

For a separate full training experiment on a suitable GPU with native EGL use `bash scripts/train_dsps.sh full`. For software rendering specify `SOFTWARE_GL=1`. The original RouteStudent BC / DAgger / V2 GPU training harness was unavailable. Only the trained RouteStudent, training records and the standalone evaluation are supplied for that stage.
