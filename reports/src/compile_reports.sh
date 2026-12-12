#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl_cache}"
mkdir -p "${MPLCONFIGDIR}"

compile_typst() {
  local src="$1"
  local dst="$2"
  if command -v typst >/dev/null 2>&1; then
    typst compile "${src}" "${dst}"
  else
    "${PYTHON_BIN}" -c "import typst, sys; typst.compile(sys.argv[1], output=sys.argv[2])" "${src}" "${dst}"
  fi
}

echo "[1/6] Generating DSPS figures..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/make_dsps_figures.py"

echo "[2/6] Generating Dribble-to-Target-Zone-and-Shoot figures..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/make_target_zone_shoot_figures.py"

echo "[3/6] Compiling DSPS Technical Report (English)..."
compile_typst "${SCRIPT_DIR}/DSPS_Technical_Report.typ" \
  "${REPO_ROOT}/reports/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf"
cp "${REPO_ROOT}/reports/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf" \
  "${REPO_ROOT}/docs/assets/dsps/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf"

echo "[4/6] Compiling DSPS Technical Report (Simplified Chinese)..."
compile_typst "${SCRIPT_DIR}/DSPS_Technical_Report_zh.typ" \
  "${REPO_ROOT}/reports/DSPS_Technical_Report_Long_Yongtu_MC64648_zh.pdf"
cp "${REPO_ROOT}/reports/DSPS_Technical_Report_Long_Yongtu_MC64648_zh.pdf" \
  "${REPO_ROOT}/docs/assets/dsps/DSPS_Technical_Report_Long_Yongtu_MC64648_zh.pdf"

echo "[5/6] Compiling Dribble to Target Zone and Shoot Technical Report (English)..."
compile_typst "${SCRIPT_DIR}/Dribble_to_Target_Zone_and_Shoot_Technical_Report.typ" \
  "${REPO_ROOT}/reports/Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf"
cp "${REPO_ROOT}/reports/Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf" \
  "${REPO_ROOT}/docs/assets/dribble_target_zone_shoot/Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf"

echo "[6/6] Compiling Dribble to Target Zone and Shoot Technical Report (Simplified Chinese)..."
compile_typst "${SCRIPT_DIR}/Dribble_to_Target_Zone_and_Shoot_Technical_Report_zh.typ" \
  "${REPO_ROOT}/reports/Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809_zh.pdf"
cp "${REPO_ROOT}/reports/Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809_zh.pdf" \
  "${REPO_ROOT}/docs/assets/dribble_target_zone_shoot/Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809_zh.pdf"

echo "Done! All 4 EN/ZH PDFs built and synced to docs/assets/."
ls -lh "${REPO_ROOT}/reports/"*.pdf
