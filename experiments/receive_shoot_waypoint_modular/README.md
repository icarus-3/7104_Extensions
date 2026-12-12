# Receive & Shoot · Modular waypoint experiments

Zhu Ruijie (MC65809)

This earlier experiment serves a rolling ball, then controls reception, alignment, shooting and landing. The final [RouteStudent](../receive_shoot_onboard_dagger_gpu_rl/) evaluates zone control from a stationary ball. These two experiments use separate initial conditions and endpoints.

Run `bash reproduce.sh --check` at the repository root for the 100 modular tests, seven release checks and eight subtests. The controller parity tests use [recorded control inputs](../../reproduce/SOURCES.md). The original 124-test log was produced in another workspace.

The modular source includes `q1_task`, `q1_train`, `q1_demo`, helper tools and the course runtime in `vendor/expert`. The historical ablations in `results/` are supplied for interpretation. Some exploratory scripts require additional research checkpoints and are outside the frozen evaluation.
