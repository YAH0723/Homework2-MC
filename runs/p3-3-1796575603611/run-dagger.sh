set -uo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
for ((j=0;j<920;j++)); do
    if [[ -f "$d/baseline-exit.txt" ]] && ! pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then break; fi
    sleep 2
done
[[ -f "$d/baseline-exit.txt" ]] || exit 1
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 2; fi
started=$SECONDS
timeout --signal=INT --kill-after=20s 1120s xvfb-run -a python -u "$d/dagger.py" 2>&1 | tee "$d/dagger.log"
code=${PIPESTATUS[0]}
printf 'dagger %s\n' "$((SECONDS-started))" >>"$d/real-wall.tsv"
printf '%s\n' "$code" >"$d/dagger-exit.txt"
exit "$code"
