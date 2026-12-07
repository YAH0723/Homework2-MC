set -euo pipefail
d="runs/$1"
export PATH="$HOME/miniconda3/envs/mc/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m py_compile "$d/dagger.py"
python -u "$d/offline.py" | tee "$d/offline.log"
