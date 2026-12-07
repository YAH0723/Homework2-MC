set -uo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
p32="runs/p3-2-1796567629077"
p31="runs/p3-1-1796564562293"
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 2; fi
sha256sum weights/policy.pt "$p32/dagger/bc.pt" "$p32/dagger/aggregated.npz" "$p32/ppo/last.pt" "$p31/dagger/bc.pt" "$p31/ppo/last.pt" >"$d/immutable.sha256"
git rev-parse HEAD >"$d/git-base.txt"
git diff --exit-code -- survive_day mc_rl/tasks.py >"$d/official-before.diff" || exit 5
started=$SECONDS
timeout --signal=INT --kill-after=20s 1750s xvfb-run -a python -u "$d/survival.py" --phase baseline --seconds 1700 2>&1 | tee "$d/baseline.log"
code=${PIPESTATUS[0]}
printf 'baseline %s\n' "$((SECONDS-started))" >>"$d/real-wall.tsv"
printf '%s\n' "$code" >"$d/baseline-exit.txt"
exit "$code"
