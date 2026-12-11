set -euo pipefail
cd "$HOME/projects/Homework2-MC"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH" PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
d=$(dirname "$0")
xvfb-run -a python -u "$d/$1.py" "${@:2}" 2>&1 | tee -a "$d/$1.log"
