set -eu
run="$1"
d="runs/$run"
deadline=$((SECONDS+1120))
while test ! -e "$d/eat-followup/summary.json" || pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; do
    if (( SECONDS > deadline )); then exit 2; fi
    sleep 3
done
bash "$d/run_real.sh" "$run" table-live-retest 195

