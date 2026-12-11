set -euo pipefail
d=$(dirname "$0")
until [[ -f "$d/finished" ]]; do sleep 2; done
bash "$d/run.sh" transfer 64
bash "$d/run.sh" transfer 128
bash "$d/run.sh" totals
