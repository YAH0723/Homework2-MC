set -euo pipefail
d="runs/$1"
export PATH="$HOME/miniconda3/envs/mc/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -s "$d/independent/summary.json"
test -s "$d/selection.json"
sha256sum -c "$d/immutable-before.sha256"
git diff --check
git diff --exit-code HEAD -- survive_day mc_rl/tasks.py tests
python "$d/summarize.py" | tee "$d/final-metrics.log"
python3 "$d/format_report.py"

