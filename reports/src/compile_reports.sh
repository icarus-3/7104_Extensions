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

echo "[1/4] Generating DSPS figures..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/make_dsps_figures.py"

echo "[2/4] Generating Receive & Shoot figures..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/make_receive_shoot_figures.py"

echo "[3/4] Compiling DSPS Technical Report..."
compile_typst "${SCRIPT_DIR}/DSPS_Technical_Report.typ" \
  "${REPO_ROOT}/reports/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf"
cp "${REPO_ROOT}/reports/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf" \
  "${REPO_ROOT}/docs/assets/dsps/DSPS_Technical_Report_Long_Yongtu_MC64648.pdf"

echo "[4/4] Compiling Receive & Shoot Technical Report..."
compile_typst "${SCRIPT_DIR}/Receive_and_Shoot_Technical_Report.typ" \
  "${REPO_ROOT}/reports/Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf"
cp "${REPO_ROOT}/reports/Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf" \
  "${REPO_ROOT}/docs/assets/receive_and_shoot/Receive_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf"

echo "Done! PDFs built and synced to docs/assets/."
ls -lh "${REPO_ROOT}/reports/"*.pdf
