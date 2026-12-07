set -euo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
end=$((SECONDS+1550))
while pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null || ! test -s "$d/ppo/last.pt" || ! grep -q '^ppo ' "$d/real-wall.tsv"; do
    if (( SECONDS>=end )); then exit 2; fi
    sleep 3
done
start=$SECONDS
set +e
timeout --signal=INT --kill-after=20s 430s xvfb-run -a python -u "$d/path_a_collect.py" 2>&1 | tee "$d/path-a-collection.log"
code=$?
set -e
printf 'path_a %s\n' "$((SECONDS-start))" >>"$d/real-wall.tsv"
if test "$code" -ne 0 && ! test -s "$d/bc-a-collection/summary.json"; then exit "$code"; fi
python -u "$d/path_a_fit.py" 2>&1 | tee "$d/path-a-fit.log"

