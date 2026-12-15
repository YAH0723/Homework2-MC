#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root even if the caller is in another directory.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -z "${JAVA_HOME:-}" && -x "${CONDA_PREFIX:-/path-not-set}/bin/java" ]]; then
    export JAVA_HOME="$CONDA_PREFIX"
fi
if [[ -n "${JAVA_HOME:-}" ]]; then
    export PATH="$JAVA_HOME/bin:$PATH"
fi
exec python -m scripts.collect_human "$@"
