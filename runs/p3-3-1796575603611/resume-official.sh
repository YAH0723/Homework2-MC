set -uo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 2; fi
[[ -f "$d/official-interface/low-level.jsonl" && ! -e "$d/official-interface/result.json" && ! -e "$d/official-interface-interrupted" ]] || exit 3
mv -- "$d/official-interface" "$d/official-interface-interrupted" || exit 4
printf 'official_interrupted 380\n' >>"$d/real-wall.tsv"
started=$SECONDS
timeout --signal=INT --kill-after=20s 1180s xvfb-run -a python -u "$d/official.py" --seconds 1150 2>&1 | tee "$d/official-retry.log"
code=${PIPESTATUS[0]}
printf 'official %s\n' "$((SECONDS-started))" >>"$d/real-wall.tsv"
printf '%s\n' "$code" >"$d/official-exit.txt"
sha256sum -c "$d/immutable.sha256" | tee "$d/immutable-check.log"
git diff --exit-code -- survive_day mc_rl/tasks.py >"$d/official-after.diff"
if (( code==0 )); then touch "$d/finished"; fi
exit "$code"
