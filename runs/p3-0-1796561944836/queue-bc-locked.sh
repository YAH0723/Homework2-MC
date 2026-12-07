set -euo pipefail
run="$1"
d="runs/$run"
end=$((SECONDS+2800))
while { test ! -s "$d/train-extra/summary.json" && test ! -s "$d/extra-skipped.txt"; } || pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; do
    if (( SECONDS >= end )); then exit 2; fi
    sleep 3
done
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
python -u "$d/compare_bc.py" 2>&1 | tee "$d/bc-training.log"
P30_CAP=840 bash "$d/run-real.sh" "$run" student-locked --weights "$d/locked-weights.json"
python -u "$d/gate.py" 2>&1 | tee "$d/gate.log"

