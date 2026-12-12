#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
src="$PWD/experiments/dribble_target_zone_shoot_modular/src"
expert="$src/vendor/expert"
models="$expert/resources/q1_description"
if [[ -n "${1:-}" ]]; then
    models="$(cd "$1" && pwd)/shared/q1-mujoco/resources/q1_description"
fi
[[ -d "$models/meshes" && -s "$models/textures/soccer.png" ]] || { echo "Missing robot meshes or texture in $models" >&2; exit 1; }
mkdir -p upstream "$src/shared/supermimic"
ln -sfnT "$models" upstream/q1_description
ln -sfnT "$expert" "$src/shared/supermimic/expert"
echo "Q1 assets ready (robot meshes, soccer ball, motions and reference trajectories)."
