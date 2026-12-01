#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m pip install -q -r requirements.txt
python -m ragmini.cli eval
cat reports/eval-report.md
