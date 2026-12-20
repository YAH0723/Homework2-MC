#!/usr/bin/env bash
# Run with the course Python environment already active.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$here/../src/mc_rl/teacher_route.py" ]]; then
    echo '缺少同版本的 route3_128/src，请拉取完整目录。' >&2
    exit 1
fi
export PYTHONPATH="$here/../src"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset MC_RL_WALK_TURNS PYTHONOPTIMIZE
case "${1:---help}" in
    --check|--verify|--help|-h) exec python -u "$here/collect.py" "$@" ;;
esac
exec xvfb-run -a python -u "$here/collect.py" "$@"
