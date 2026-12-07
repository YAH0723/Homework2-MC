set -eo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
mode="$2"
cap="$3"
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 1; fi
timeout --signal=INT --kill-after=20s "${cap}s" xvfb-run -a python -u "$d/real_checks.py" "$mode" 2>&1 | tee "$d/$mode.log"
