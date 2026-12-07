set -eu
run="$1"
d="runs/$run"
end=$((SECONDS+1090))
while test ! -s "$d/train-a/summary.json" || pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; do
  if (( SECONDS >= end )); then exit 2; fi
  sleep 3
done
bash "$d/run-real.sh" "$run" dev-a

