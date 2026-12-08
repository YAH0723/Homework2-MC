#!/usr/bin/env bash
# Match setup.sh: third-party Conda hooks are not nounset-safe.
set -eo pipefail
BASELINES_TOOLS=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -f "$BASELINES_TOOLS/activate.sh" ]]; then source "$BASELINES_TOOLS/activate.sh"; fi
BASELINES_REPO="${BASELINES_REPO:-$HOME/projects/Homework2-MC-baselines}"
python "$BASELINES_TOOLS/baselines.py" doctor --repo "$BASELINES_REPO"
if [[ ! -f "$BASELINES_REPO/results/public_baselines_ar1_4483053/smoke-real.json" ]]; then
  python -u "$BASELINES_TOOLS/baselines.py" smoke-real --repo "$BASELINES_REPO"
fi
python -u "$BASELINES_TOOLS/baselines.py" run --repo "$BASELINES_REPO"
python "$BASELINES_TOOLS/baselines.py" package --repo "$BASELINES_REPO"
