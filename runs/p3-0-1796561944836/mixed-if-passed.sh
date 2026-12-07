set -euo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
readarray -t setup < <(python - "$d" <<'PY'
import json
from pathlib import Path
import sys
folder = Path(sys.argv[1])
gate = json.loads((folder/"locked-gate.json").read_text())
weights = json.loads((folder/"locked-weights.json").read_text())
if not gate["open_mixed"]:
    raise SystemExit("locked-world skill gate did not pass")
print(weights["selected_variant"])
spent = sum(json.loads(path.read_text())["runtime_s"] for path in folder.glob("*/summary.json"))
if spent >= 2600:
    raise SystemExit("insufficient machine time for mixed trial")
print(192 if spent <= 2200 else 128)
print(512 if spent <= 2200 else 256)
PY
)
test "${#setup[@]}" -eq 3
for phase in dagger ppo; do
    if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 1; fi
    started=$SECONDS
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
    if (( nominal < 150 )); then printf 'Machine time reserved for comparison
' >&2; exit 2; fi
    if test "$phase" = dagger; then
        timeout --signal=INT --kill-after=20s "${nominal}s" xvfb-run -a python -u "$d/dagger_round.py" "${setup[0]}" "${setup[1]}" 2>&1 | tee "$d/dagger-real.log"
    else
        timeout --signal=INT --kill-after=20s "${nominal}s" xvfb-run -a python -u scripts/mcrl.py ppo \
            --env minerl --num-envs 1 --start-delay 0 --pov-size 64 --action-repeat 8 --device cpu \
            --seed 23 --torch-threads 1 --run "$d/ppo" --init "$d/dagger/bc.pt" \
            --tasks wood,craft,shelter --train-seeds 1847,1848,1849 --staged 0 --task-weights '{"wood":1,"craft":1,"shelter":1}' \
            --critic-warmup 1 --rollout-steps 64 --epochs 2 --minibatch 32 --total-steps "${setup[2]}" \
            --max-episodes 10 --total-ticks 24000 --lr .0001 --bc-coef .55 --bc-decay .98 --bc-min .4 \
            2>&1 | tee "$d/ppo-real.log"
    fi
    printf '%s %s\n' "$phase" "$((SECONDS-started))" >> "$d/mixed-wall.tsv"
    sleep 3
done


