set -uo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
for ((i=0;i<280;i++)); do
    if [[ -f "$d/real-wall.tsv" ]] && ! pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then break; fi
    sleep 2
done
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 2; fi
source="runs/p3-1-1796564562293/dagger"
init="$source/bc.pt"
if [[ -f "$d/mask-decision.json" ]] && python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["adopt"])' "$d/mask-decision.json"; then init="$d/start-zero.pt"; fi
[[ -f "$init" ]] || exit 3
started=$SECONDS
timeout --signal=INT --kill-after=20s 1050s xvfb-run -a python -u "$d/dagger.py" --init "$init" \
    --retain-demos "$source/aggregated.npz" 2>&1 | tee "$d/dagger.log"
code=${PIPESTATUS[0]}
printf 'dagger %s\n' "$((SECONDS-started))" >>"$d/real-wall.tsv"
printf '%s\n' "$code" >"$d/dagger-exit.txt"
exit "$code"
