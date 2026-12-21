#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD/runner" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset MC_RL_WALK_TURNS PYTHONOPTIMIZE
sha256sum --quiet -c frozen.sha256
case "${1:-}" in
  import) echo "03 版不导入历史原片。保留旧目录，在新目录重采。" >&2; exit 2 ;;
  pilot|rest) exec xvfb-run -a python -u team.py "$@" ;;
  *) exec python -u team.py "$@" ;;
esac
