set -euo pipefail
d="runs/$1"
export PATH="$HOME/miniconda3/envs/mc/bin:$PATH"
export PYTHONPATH="$PWD"
git status --short --untracked-files=no >"$d/tracked-status.txt"
git diff --exit-code -- survive_day mc_rl/tasks.py >"$d/protected-source.diff"
( for file in models.py imitation.py ppo.py; do
  git diff --no-index -- "$d/pre-p32/mc_rl/$file" "mc_rl/$file" || test $? -eq 1
done ) >"$d/P3_2_CODE.diff"
git rev-parse HEAD >"$d/git-base.txt"
python -m py_compile "$d/retention.py" "$d/evaluate.py"
exec python -u "$d/resources.py"
