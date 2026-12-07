set -euo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
end=$((SECONDS+2110))
while pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null || ! test -s "$d/new-bc/result.json"; do
    if (( SECONDS>=end )); then exit 2; fi
    sleep 3
done
for stage in dev independent; do
    end=$((SECONDS+45))
    while pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; do
        if (( SECONDS>=end )); then exit 2; fi
        sleep 2
    done
    spent=$(awk '{s+=$2} END{print s+0}' "$d/real-wall.tsv")
    if test "$stage" = dev; then
        left=$((3510-spent-340))
        (( left>0 )) || exit 3
        cap=$((left<1280?left:1280))
    else
        left=$((3510-spent))
        (( left>0 )) || exit 3
        cap=$((left<360?left:360))
    fi
    started=$SECONDS
    set +e
    timeout --signal=INT --kill-after=20s "$((cap+25))s" xvfb-run -a python -u "$d/eval.py" "$stage" --seconds "$cap" 2>&1 | tee "$d/$stage.log"
    code=$?
    set -e
    printf '%s %s\n' "$stage" "$((SECONDS-started))" >>"$d/real-wall.tsv"
    test "$code" -eq 0 || exit "$code"
done

