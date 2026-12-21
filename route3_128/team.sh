#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == resume03 && $# -ge 3 && $3 != /* ]]; then
    set -- "$1" "$2" "$PWD/$3" "${@:4}"
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD/runner" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset MC_RL_WALK_TURNS PYTHONOPTIMIZE
sha256sum --quiet -c frozen.sha256
case "${1:-}" in
  resume03) shift; exec python -u upgrade03.py 01 "$@" ;;
  import) echo "请使用 resume03，详见 BATCH01.md" >&2; exit 2 ;;
  pilot|rest) exec xvfb-run -a python -u team.py "$@" ;;
  *) exec python -u team.py "$@" ;;
esac
