set -eu
run="$1"
d="runs/$run"
end=$((SECONDS+2100))
while test ! -s "$d/dev-a/summary.json" || pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; do
  if (( SECONDS >= end )); then exit 2; fi
  sleep 3
done
seconds=$(python3 - "$d" <<'PY'
from pathlib import Path
import json
import sys
d=Path(sys.argv[1])
print(int(sum(json.loads((d/p/"summary.json").read_text())["runtime_s"] for p in ("train-a","dev-a"))))
PY
)
if (( seconds >= 1640 )); then
    printf '%s\n' "Extra training collection deferred to reserve independent evaluation time." >"$d/extra-skipped.txt"
    exit 0
fi
P30_CAP=810 bash "$d/run-real.sh" "$run" train-extra

