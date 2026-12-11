set -euo pipefail
d=$(dirname "$0")
while kill -0 485 2>/dev/null && [[ ! -f "$d/6309.json" ]]; do sleep 3; done
test -f "$d/6309.json"
bash "$d/run.sh" fit 64
bash "$d/run.sh" fit 128
bash "$d/run.sh" summarize
bash "$d/run.sh" play 64
bash "$d/run.sh" play 128
touch "$d/finished"
