set -euo pipefail
d="runs/$1"
export PATH="$HOME/miniconda3/envs/mc/bin:$PATH"
export PYTHONPATH="$PWD"
python -m py_compile "$d/evidence.py"
git diff --check -- mc_rl/models.py mc_rl/imitation.py mc_rl/ppo.py
sha256sum -c "$d/immutable.sha256"
cmp -- "$d/dagger/retained-original.npz" runs/p3-1-1796564562293/dagger/aggregated.npz
python -u "$d/evidence.py"
