#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
run="${1:-runs/teacher-wood-demo}"
if [[ -e "$run" || -e "$run.tests.log" ]]; then
  echo 'Choose a fresh output path.' >&2
  exit 2
fi
mkdir -p "$(dirname "$run")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export LP_NUM_THREADS="${LP_NUM_THREADS:-2}" PYTHONUNBUFFERED=1
xvfb-run -a python -m unittest discover -s tests -v > "$run.tests.log" 2>&1
xvfb-run -a python -u -m scripts.collect_route3 \
  --jobs teacher_release/jobs.json --out "$run" --limit 3600 \
  --full-teacher-audit --teacher-mode visual_first
python -m scripts.check_route3 "$run/paired"
python -m scripts.audit_visible_teacher "$run"
