#!/usr/bin/env bash
# From a course Linux environment with MineRL, Java and Xvfb already installed.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MC_RL_WALK_TURNS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
if [[ -z "${JAVA_HOME:-}" && -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/java" ]]; then
    export JAVA_HOME="$CONDA_PREFIX"
fi
if [[ "${1:-}" == "--view" ]]; then
    [[ $# == 2 && -d "$2/run" ]] || { echo "Usage: $0 --view DIR_WITH_RUN" >&2; exit 2; }
    out=$2
else
    seed=${1:-86243}
    [[ $# -le 1 && "$seed" =~ ^[1-9][0-9]{0,8}$ ]] || { echo "Usage: $0 [positive-dev-seed]" >&2; exit 2; }
    # Let the standard collector enforce the split registry and reject official seeds.
    mkdir -p runs
    out=$(mktemp -d "runs/teacher-dev-$seed-XXXXXXXX")
    printf '[{"task":"survive_day","seed":%s,"steps":3100,"split":"dev"}]\n' "$seed" > "$out/jobs.json"
    echo "Output: $out"
    xvfb-run -a -s "-screen 0 1024x768x24 -nolisten tcp" python -u -m scripts.collect_route3 \
        --jobs "$out/jobs.json" --out "$out/run" --limit 3100 2>&1 | tee "$out/live.log"
    python -m scripts.check_route3 "$out/run/paired" 2>&1 | tee "$out/paired.log"
fi
if [[ -e "$out/QUALITY.html" || -e "$out/NARRATED.html" || -e "$out/viewer-frames" ]]; then
    echo "Viewer already exists. Use a new directory containing a copy of run/." >&2
    exit 2
fi
python scripts/day_view/quality_view.py "$out"
python scripts/day_view/narrate.py "$out"
echo "Replay: $out/NARRATED.html"
