set -euo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc" PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
export PATH="$JAVA_HOME/bin:$PATH"
p="runs/p3-1-1796564562293"
sha256sum weights/policy.pt "$p/dagger/bc.pt" "$p/dagger/aggregated.npz" "$p/ppo/last.pt" "$p/new-bc/bc.pt" runs/p3-0-1796561944836/bc-targeted-full.pt >"$d/immutable.sha256"
python -u "$d/mask_offline.py" | tee "$d/mask-offline.log"
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 1; fi
start=$SECONDS
timeout --signal=INT --kill-after=20s 510s xvfb-run -a python -u "$d/mask_ab.py" 2>&1 | tee "$d/mask-ab.log"
printf 'mask_ab %s\n' "$((SECONDS-start))" >>"$d/real-wall.tsv"

