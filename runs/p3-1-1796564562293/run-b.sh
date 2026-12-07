set -euo pipefail
d="runs/$1"
base="runs/p3-0-1796561944836"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 1; fi
sha256sum weights/policy.pt "$base/bc-targeted-full.pt" "$base/bc-whole.pt" "$base/data-targeted-full.npz" "$base/food-final-fragments.npz" >"$d/immutable-before.sha256"
python -u "$d/offline_diag.py" | tee "$d/offline-diagnosis.log"
started=$SECONDS
timeout --signal=INT --kill-after=20s 570s xvfb-run -a python -u "$d/dagger_real.py" --init "$base/bc-targeted-full.pt" --retain-demos "$base/data-targeted-full.npz" 2>&1 | tee "$d/dagger.log"
printf 'dagger %s\n' "$((SECONDS-started))" >>"$d/real-wall.tsv"
while pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; do sleep 2; done
started=$SECONDS
timeout --signal=INT --kill-after=25s 780s xvfb-run -a python -u scripts/mcrl.py ppo \
   --env minerl --num-envs 1 --start-delay 0 --pov-size 64 --action-repeat 8 --device cpu \
   --seed 27 --torch-threads 1 --run "$d/ppo" --init "$d/dagger/bc.pt" \
   --tasks wood,craft,shelter --train-seeds 1863,1864,1865,1866 --staged 0 \
   --critic-warmup 1 --rollout-steps 64 --epochs 2 --minibatch 32 --total-steps 768 \
   --max-episodes 10 --total-ticks 60000 --replay-every 1 --lr .0001 --bc-coef .55 --bc-decay .98 --bc-min .4 \
   2>&1 | tee "$d/ppo.log"
printf 'ppo %s\n' "$((SECONDS-started))" >>"$d/real-wall.tsv"
sha256sum -c "$d/immutable-before.sha256"

