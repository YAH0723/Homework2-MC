set -euo pipefail
d="runs/$1"
export PATH="$HOME/miniconda3/envs/mc/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u "$d/audit_pre.py" | tee "$d/pretraining-audit.log"
python -m py_compile "$d/dagger.py" "$d/ppo_run.py"
