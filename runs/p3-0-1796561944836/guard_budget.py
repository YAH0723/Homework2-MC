from pathlib import Path
r=Path(__file__).resolve().parent
p=r/"run-real.sh"
s=p.read_text()
old='timeout --signal=INT --kill-after=20s "DOLLAR{P30_CAP:-1060}s"'
new='''available=$(python - "$dir" <<'PY'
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
cap="DOLLAR{P30_CAP:-1060}"
if (( cap > available )); then cap="$available"; fi
if (( cap < 60 )); then printf 'Machine time exhausted\n' >&2; exit 2; fi
timeout --signal=INT --kill-after=20s "DOLLAR{cap}s"'''
old=old.replace("DOLLAR",chr(36))
new=new.replace("DOLLAR",chr(36))
assert s.count(old)==1
p.write_text(s.replace(old,new))
p=r/"mixed-if-passed.sh"
s=p.read_text()
s=s.replace('decisions = sum(json.loads(path.read_text())["runtime_s"] for path in folder.glob("*/summary.json"))',
            'spent = sum(json.loads(path.read_text())["runtime_s"] for path in folder.glob("*/summary.json"))')
s=s.replace('if decisions >= 3100:','if spent >= 2600:')
s=s.replace('192 if decisions <= 2600 else 128','192 if spent <= 2200 else 128')
s=s.replace('512 if decisions <= 2350 else 256','512 if spent <= 2200 else 256')
s=s.replace('    started=$SECONDS','''    started=$SECONDS
    remaining=$(python - "$d" <<'PY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1])
spent=sum(json.loads(p.read_text())["runtime_s"] for p in root.glob("*/summary.json"))
ledger=root/"mixed-wall.tsv"
if ledger.exists():
    spent+=sum(int(line.split()[-1]) for line in ledger.read_text().splitlines() if line.strip())
print(max(0,3000-int(spent)))
PY
)
    nominal=330
    if test "$phase" = ppo; then nominal=500; fi
    if (( nominal > remaining )); then nominal="$remaining"; fi
    if (( nominal < 150 )); then printf 'Machine time reserved for comparison\n' >&2; exit 2; fi''')
s=s.replace('330s xvfb-run','"DOLLAR{nominal}s" xvfb-run').replace('500s xvfb-run','"DOLLAR{nominal}s" xvfb-run')
p.write_text(s.replace("DOLLAR",chr(36)))

