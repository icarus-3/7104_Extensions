#!/usr/bin/env bash
# Optional CUDA workflow. Keep trained outputs separate from the graded checkpoints.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
py="${PYTHON_BIN:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
bash scripts/setup_upstream_assets.sh
dir="experiments/dsps_gpu_rl_amp_slalom_shoot"
mkdir -p runs
out="$(mktemp -d "$PWD/runs/train-XXXXXXXX")"
echo "Training results $out"
common=()
if [[ "${SOFTWARE_GL:-0}" == 1 ]]; then
  common+=(--software-gl)
  export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe MESA_GL_VERSION_OVERRIDE=4.5
fi
case "${1:-smoke}" in
  smoke)
    "$py" "$dir/src/train_shoot_teacher.py" --out-dir "$out/teacher" --num-envs 16 --max-iters 1 --eval-workers 6
    "$py" "$dir/src/train_vision_shoot.py" --out-dir "$out/student" --workers 12 --rounds 1 --eps-r0 4 --epochs-r0 1 --batch-size 2 "${common[@]}"
    ;;
  full)
    "$py" "$dir/src/train_shoot_teacher.py" --out-dir "$out/teacher"
    teacher="$out/teacher/best.pt"
    [[ -s "$teacher" ]] || { echo "No teacher reached the difficulty threshold" >&2; exit 1; }
    "$py" "$dir/src/train_vision_shoot.py" --out-dir "$out/student" --teacher-ckpt "$teacher" "${common[@]}"
    "$py" "$dir/src/train_vision_shoot.py" --out-dir "$out/refine" --teacher-ckpt "$teacher" \
      --polish --warm-start "$out/student/best.pt" --rounds 3 --eps-r0 600 --eps-dagger 500 --epochs-r0 12 --epochs-dagger 12 "${common[@]}"
    ;;
  *) echo "Usage: bash scripts/train_dsps.sh [smoke|full]" >&2; exit 1 ;;
esac
