#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if ! command -v python3.12 >/dev/null; then
    echo "Requires Ubuntu 24.04 x86-64, Python 3.12 and Mesa. See START_HERE.txt." >&2
    exit 1
fi
exec python3.12 -I -B reproduce/launch.py "$@"
