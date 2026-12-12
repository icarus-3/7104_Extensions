#!/usr/bin/env bash
# Deterministic report compiler using bundled reproduce/fonts (zero system-font drift).
#
# Modes:
#   bash reports/src/compile_reports.sh [summary.json]
#       Safe default: compiles figures and all 4 EN/ZH PDFs into $OUT_DIR (default: runs/reports)
#       without modifying any SHA-256-tracked files in reports/ or docs/assets/.
#
#   bash reports/src/compile_reports.sh --in-place [summary.json]
#       Maintainer / isolated staging mode (used by reproduce/launch.py inside /tmp):
#       writes reports/src/figs/, reports/*.pdf, and docs/assets/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if python3 -c "import matplotlib, typst" >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif [[ -x "${REPO_ROOT}/.q1-cache/venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.q1-cache/venv/bin/python"
  elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

IN_PLACE=0
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/runs/reports}"
SUMMARY_JSON=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --in-place)
      IN_PLACE=1
      shift
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    *)
      SUMMARY_JSON="$1"
      shift
      ;;
  esac
done

export SOURCE_DATE_EPOCH=1797033600
export TZ=UTC
export PYTHONHASHSEED=0
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl_cache}"
mkdir -p "${MPLCONFIGDIR}"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

if [[ -n "${SUMMARY_JSON}" ]]; then
  cp -- "${SUMMARY_JSON}" "${WORK_DIR}/results.json"
else
  "${PYTHON_BIN}" "${REPO_ROOT}/reproduce/aggregate.py" \
    "${REPO_ROOT}/reproduce/reference" "${WORK_DIR}" >/dev/null
  cp "${WORK_DIR}/summary.json" "${WORK_DIR}/results.json"
fi

if [[ "${IN_PLACE}" -eq 1 ]]; then
  BUILD_SRC="${SCRIPT_DIR}"
  FIG_DIR="${SCRIPT_DIR}/figs"
  PDF_DIR="${REPO_ROOT}/reports"
  DSPS_DOCS="${REPO_ROOT}/docs/assets/dsps"
  TZS_DOCS="${REPO_ROOT}/docs/assets/dribble_target_zone_shoot"
  cp "${WORK_DIR}/results.json" "${BUILD_SRC}/results.json"
else
  BUILD_SRC="${WORK_DIR}/src"
  mkdir -p "${BUILD_SRC}"
  cp "${SCRIPT_DIR}"/*.typ "${BUILD_SRC}/"
  cp "${WORK_DIR}/results.json" "${BUILD_SRC}/results.json"
  FIG_DIR="${BUILD_SRC}/figs"
  PDF_DIR="${OUT_DIR}"
  DSPS_DOCS=""
  TZS_DOCS=""
fi

mkdir -p "${FIG_DIR}" "${PDF_DIR}"

echo "[1/6] Generating DSPS figures..."
if [[ -n "${DSPS_DOCS}" ]]; then
  "${PYTHON_BIN}" "${SCRIPT_DIR}/make_dsps_figures.py" \
    --results "${BUILD_SRC}/results.json" --fig-dir "${FIG_DIR}" --docs-dir "${DSPS_DOCS}"
else
  "${PYTHON_BIN}" "${SCRIPT_DIR}/make_dsps_figures.py" \
    --results "${BUILD_SRC}/results.json" --fig-dir "${FIG_DIR}"
fi

echo "[2/6] Generating Dribble-to-Target-Zone-and-Shoot figures..."
if [[ -n "${TZS_DOCS}" ]]; then
  "${PYTHON_BIN}" "${SCRIPT_DIR}/make_target_zone_shoot_figures.py" \
    --results "${BUILD_SRC}/results.json" --fig-dir "${FIG_DIR}" --docs-dir "${TZS_DOCS}"
else
  "${PYTHON_BIN}" "${SCRIPT_DIR}/make_target_zone_shoot_figures.py" \
    --results "${BUILD_SRC}/results.json" --fig-dir "${FIG_DIR}"
fi

echo "[3-6/6] Compiling all 4 EN/ZH PDFs with bundled reproduce/fonts (deterministic)..."
"${PYTHON_BIN}" - "${BUILD_SRC}" "${PDF_DIR}" "${REPO_ROOT}/reproduce/fonts" "${DSPS_DOCS}" "${TZS_DOCS}" <<'PY'
import shutil
import sys
from pathlib import Path
import typst

build_src = Path(sys.argv[1])
pdf_dir = Path(sys.argv[2])
font_dir = str(Path(sys.argv[3]).resolve())
dsps_docs = Path(sys.argv[4]) if sys.argv[4] else None
tzs_docs = Path(sys.argv[5]) if sys.argv[5] else None

jobs = [
    ("DSPS_Technical_Report.typ", "DSPS_Technical_Report_Long_Yongtu_MC64648.pdf", dsps_docs),
    ("DSPS_Technical_Report_zh.typ", "DSPS_Technical_Report_Long_Yongtu_MC64648_zh.pdf", dsps_docs),
    ("Dribble_to_Target_Zone_and_Shoot_Technical_Report.typ",
     "Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809.pdf", tzs_docs),
    ("Dribble_to_Target_Zone_and_Shoot_Technical_Report_zh.typ",
     "Dribble_to_Target_Zone_and_Shoot_Technical_Report_Zhu_Ruijie_MC65809_zh.pdf", tzs_docs),
]
for src_name, pdf_name, sync_dir in jobs:
    src = build_src / src_name
    dst = pdf_dir / pdf_name
    typst.compile(
        str(src),
        output=str(dst),
        ignore_system_fonts=True,
        font_paths=[font_dir],
        timestamp=1797033600,
    )
    if sync_dir is not None:
        sync_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dst, sync_dir / pdf_name)
    print(f"  built {dst}")
PY

if [[ "${IN_PLACE}" -eq 0 ]]; then
  mkdir -p "${PDF_DIR}/figs"
  cp "${FIG_DIR}"/*.png "${PDF_DIR}/figs/"
  echo "Done! Built 4 PDFs + PNG figures in ${PDF_DIR} (repository tracked files untouched)."
else
  echo "Done! All 4 EN/ZH PDFs built in-place and synced to docs/assets/."
fi
ls -lh "${PDF_DIR}"/*.pdf
