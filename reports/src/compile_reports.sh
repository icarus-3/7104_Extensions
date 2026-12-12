#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
py="${PYTHON_BIN:-python3}"
export SOURCE_DATE_EPOCH=1797033600 TZ=UTC
if [[ $# -eq 1 ]]; then
    cp -- "$1" reports/src/results.json
else
    results="$(mktemp -d)"
    "$py" reproduce/aggregate.py reproduce/reference "$results"
    cp "$results/summary.json" reports/src/results.json
fi
"$py" reports/src/make_dsps_figures.py
"$py" reports/src/make_receive_shoot_figures.py
"$py" - <<'PY'
import shutil
from pathlib import Path
import typst
for stem, author, folder in (("DSPS", "Long_Yongtu_MC64648", "dsps"),
                              ("Receive_and_Shoot","Zhu_Ruijie_MC65809","receive_and_shoot")):
    for suffix in ("", "_zh"):
        src = Path(f"reports/src/{stem}_Technical_Report{suffix}.typ")
        pdf = Path(f"reports/{stem}_Technical_Report_{author}{suffix}.pdf")
        typst.compile(str(src), output=str(pdf), ignore_system_fonts=True,
                      font_paths=[str(Path("reproduce/fonts").resolve())], timestamp=1797033600)
        shutil.copyfile(pdf, Path("docs/assets") / folder / pdf.name)
        print(pdf)
PY
