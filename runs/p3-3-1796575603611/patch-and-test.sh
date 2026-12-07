set -euo pipefail
d="runs/$1"
export PATH="$HOME/miniconda3/envs/mc/bin:$PATH"
export PYTHONPATH="$PWD"
python "$d/patch_replay.py"
git diff --check -- mc_rl/ppo.py
(git diff --no-index -- "$d/pre-p33-ppo.py" mc_rl/ppo.py || test $? -eq 1) >"$d/P3_3_CODE.diff"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v >"$d/unittest.log" 2>&1
tail -6 "$d/unittest.log"
