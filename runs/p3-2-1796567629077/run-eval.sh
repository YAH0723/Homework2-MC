set -uo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
for ((i=0;i<1550;i++)); do
    if [[ -f "$d/ppo-exit.txt" ]] && ! pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then break; fi
    sleep 2
done
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 2; fi
[[ -f "$d/dagger/bc.pt" ]] || exit 3
python -u "$d/retention.py" 2>&1 | tee "$d/retention.log"
[[ -f "$d/retention.json" ]] || exit 4
run_phase(){
    local phase="$1" ceiling="$2" reserve="$3" used limit start code
    used=$(awk '{s+=$2} END{print s}' "$d/real-wall.tsv")
    limit=$((5400 - used - reserve - 35))
    if (( limit > ceiling )); then limit=$ceiling; fi
    if (( limit < 75 )); then return 0; fi
    start=$SECONDS
    timeout --signal=INT --kill-after=18s "${limit}s" xvfb-run -a python -u "$d/evaluate.py" "$phase" --seconds "$limit" 2>&1 | tee "$d/$phase.log"
    code=${PIPESTATUS[0]}
    printf '%s %s\n' "$phase" "$((SECONDS-start))" >>"$d/real-wall.tsv"
    printf '%s\n' "$code" >"$d/$phase-exit.txt"
}
run_phase dev 770 290
for ((i=0;i<30;i++)); do
    if ! pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then break; fi
    sleep 2
done
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 5; fi
if [[ -f "$d/selection.json" ]]; then run_phase independent 300 0; fi
sha256sum -c "$d/immutable.sha256" | tee "$d/immutable-check.log"
touch "$d/eval-done"
