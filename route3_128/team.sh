#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD/runner" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset MC_RL_WALK_TURNS PYTHONOPTIMIZE
sha256sum --quiet -c frozen.sha256
if [[ "${1:-}" = import ]]; then shift; exec python -u import01.py "$@"; fi
case "${1:-}" in
  pilot|rest) exec xvfb-run -a python -u team.py "$@" ;;
  *) exec python -u team.py "$@" ;;
esac
