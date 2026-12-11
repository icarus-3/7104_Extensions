#!/usr/bin/env bash
# Link Q1 robot meshes & textures from the official course repository:
#   https://github.com/MohismLab/master_project_q1_robot_soccer
# Works identically on Native Linux and Windows WSL2.
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/setup_upstream_assets.sh /path/to/master_project_q1_robot_soccer"
  exit 1
fi

UPSTREAM_ROOT="$(cd "$1" && pwd)"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Locate q1_description inside upstream clone (handles standard repo layouts)
CANDIDATES=(
  "${UPSTREAM_ROOT}/shared/q1-mujoco/resources/q1_description"
  "${UPSTREAM_ROOT}/q1-mujoco/resources/q1_description"
  "${UPSTREAM_ROOT}/resources/q1_description"
  "${UPSTREAM_ROOT}/q1_description"
)

FOUND=""
for c in "${CANDIDATES[@]}"; do
  if [[ -d "${c}/meshes" ]]; then
    FOUND="${c}"
    break
  fi
done

if [[ -z "${FOUND}" ]]; then
  echo "ERROR: Could not locate q1_description/meshes inside ${UPSTREAM_ROOT}"
  echo "Expected e.g. ${UPSTREAM_ROOT}/shared/q1-mujoco/resources/q1_description/meshes"
  exit 1
fi

mkdir -p "${REPO_ROOT}/upstream"
ln -sfn "${FOUND}" "${REPO_ROOT}/upstream/q1_description"

echo "Linked upstream Q1 assets:"
echo "  ${REPO_ROOT}/upstream/q1_description -> ${FOUND}"
echo "  Meshes found: $(ls -1 "${REPO_ROOT}/upstream/q1_description/meshes" | wc -l | tr -d ' ') files"
if [[ -f "${REPO_ROOT}/upstream/q1_description/textures/soccer.png" ]]; then
  echo "  Ball texture: OK (textures/soccer.png)"
else
  echo "  WARNING: textures/soccer.png not found under ${FOUND}"
fi
