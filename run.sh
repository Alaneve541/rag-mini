#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -m pipless 2>/dev/null || true
python -m ragmini.cli eval
cat reports/eval-report.md
