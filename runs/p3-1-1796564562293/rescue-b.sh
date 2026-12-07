set -euo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
end=$((SECONDS+680))
while pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null || ! test -s "$d/dagger/aggregated.npz"; do
    if (( SECONDS>=end )); then exit 2; fi
    sleep 3
done
sleep 3
if test -s "$d/dagger/result.json"; then
    exit 0
fi
python - "$d" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1])
a=p/"dagger/aggregated.npz"
b=p/"offline-diagnosis.log"
wall=round(a.stat().st_mtime-b.stat().st_mtime)
(p/"real-wall.tsv").write_text(f"dagger {wall}\n")
PY
python -u "$d/dagger_fit.py" | tee "$d/dagger-recovery.log"
started=$SECONDS
set +e
timeout --signal=INT --kill-after=25s 780s xvfb-run -a python -u scripts/mcrl.py ppo \
   --env minerl --num-envs 1 --start-delay 0 --pov-size 64 --action-repeat 8 --device cpu \
   --seed 27 --torch-threads 1 --run "$d/ppo" --init "$d/dagger/bc.pt" \
   --tasks wood,craft,shelter --train-seeds 1863,1864,1865,1866 --staged 0 \
   --critic-warmup 1 --rollout-steps 64 --epochs 2 --minibatch 32 --total-steps 768 \
   --max-episodes 10 --total-ticks 60000 --replay-every 1 --lr .0001 --bc-coef .55 --bc-decay .98 --bc-min .4 \
   2>&1 | tee "$d/ppo.log"
code=$?
set -e
printf 'ppo %s\n' "$((SECONDS-started))" >>"$d/real-wall.tsv"
sha256sum -c "$d/immutable-before.sha256"
exit "$code"

