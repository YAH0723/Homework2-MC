set -euo pipefail
d="runs/$1"
export PATH="$HOME/miniconda3/envs/mc/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -f "$d/finished"
git diff --check -- mc_rl/ppo.py
git diff --exit-code -- survive_day mc_rl/tasks.py
sha256sum -c "$d/immutable.sha256"
cmp -- "$d/dagger/retained-history.npz" runs/p3-2-1796567629077/dagger/aggregated.npz
python -u "$d/protocol_motion.py"
python -u "$d/report.py"
