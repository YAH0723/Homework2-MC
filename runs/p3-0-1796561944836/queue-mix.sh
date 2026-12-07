set -euo pipefail
run="$1"
d="runs/$run"
until test -s "$d/locked-gate.json"; do
    if (( SECONDS >= 3450 )); then exit 2; fi
    sleep 4
done
if ! python3 - "$d/locked-gate.json" <<'PY'
import json
import sys
raise SystemExit(0 if json.load(open(sys.argv[1]))["open_mixed"] else 1)
PY
then
    printf 'Mixed training skipped: repeated locked-world skill gate did not pass.\n' >"$d/mixed-skipped.txt"
    exit 0
fi
while pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; do sleep 3; done
bash "$d/mixed-if-passed.sh" "$run"
python3 - "$d" <<'PY'
import json
from pathlib import Path
import sys
d=Path(sys.argv[1])
gate=json.loads((d/"locked-weights.json").read_text())
data={"mixed_weights":{"bc":gate["locked_weights"]["selected"], "dagger":str(d/"dagger/bc.pt"),"ppo":str(d/"ppo/last.pt")}}
for path in data["mixed_weights"].values():
    assert Path(path).is_file(), path
(d/"mixed-weights.json").write_text(json.dumps(data,indent=2)+"\n")
PY
while pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; do sleep 3; done
P30_CAP=610 bash "$d/run-real.sh" "$run" mixed-compare --weights "$d/mixed-weights.json"

