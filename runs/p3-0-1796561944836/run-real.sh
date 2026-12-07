set -euo pipefail
dir="runs/$1"
shift
phase="$1"
shift
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then
  printf 'Real Minecraft/Xvfb is already running\n' >&2
  exit 1
fi
available=$(python - "$dir" <<'PY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1])
spent=sum(json.loads(p.read_text())["runtime_s"] for p in root.glob("*/summary.json"))
mixed=root/"mixed-wall.tsv"
if mixed.exists():
    spent+=sum(int(line.split()[-1]) for line in mixed.read_text().splitlines() if line.strip())
print(max(0,3500-int(spent)))
PY
)
cap="${P30_CAP:-1060}"
if (( cap > available )); then cap="$available"; fi
if (( cap < 60 )); then printf 'Machine time exhausted
' >&2; exit 2; fi
timeout --signal=INT --kill-after=20s "${cap}s" xvfb-run -a python -u "$dir/p30_real.py" "$phase" "$@" 2>&1 | tee "$dir/$phase.log"


