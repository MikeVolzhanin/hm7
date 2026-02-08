#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: ./scripts/run_poc.sh /path/to/hh.csv [out_dir]"
  exit 1
fi

CSV_PATH="$1"
OUT_DIR="${2:-./output}"

python -m hh_level_poc --csv "$CSV_PATH" --out "$OUT_DIR" --run-anti-leak
