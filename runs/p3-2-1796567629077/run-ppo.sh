set -uo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
for ((i=0;i<550;i++)); do
    if [[ -f "$d/dagger-exit.txt" ]] && ! pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then break; fi
    sleep 2
done
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 2; fi
[[ -f "$d/dagger/bc.pt" ]] || exit 3
used=$(awk '{s+=$2} END{print s}' "$d/real-wall.tsv")
reserve=1100
limit=$((5400 - used - reserve - 40))
if (( limit > 2700 )); then limit=2700; fi
if (( limit < 480 )); then exit 4; fi
printf 'used_before %s\nppo_timeout %s\neval_reserve %s\n' "$used" "$limit" "$reserve" >"$d/ppo-wall-plan.txt"
started=$SECONDS
timeout --signal=INT --kill-after=25s "${limit}s" xvfb-run -a python -u "$d/ppo_run.py" --steps 2304 --max-episodes 92 2>&1 | tee "$d/ppo.log"
code=${PIPESTATUS[0]}
printf 'ppo %s\n' "$((SECONDS-started))" >>"$d/real-wall.tsv"
printf '%s\n' "$code" >"$d/ppo-exit.txt"
exit "$code"
