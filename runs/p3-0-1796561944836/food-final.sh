set -euo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 1; fi
timeout --signal=INT --kill-after=20s 340s xvfb-run -a python -u "$d/food_final.py" 2>&1 | tee "$d/food-final.log"

