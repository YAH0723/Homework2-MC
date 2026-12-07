set -uo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
for ((j=0;j<570;j++)); do
    if [[ -f "$d/dagger-exit.txt" ]] && ! pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then break; fi
    sleep 2
done
[[ -f "$d/dagger/bc.pt" && -f "$d/offline.json" ]] || exit 1
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 2; fi
used=$(python -c 'import json,sys,pathlib as p; d=p.Path(sys.argv[1]); m=[int(v.split()[1]) for v in (d/"real-wall.tsv").read_text().splitlines()]; b=json.loads((d/"baseline/summary.json").read_text()); g=json.loads((d/"dagger/result.json").read_text()); print(int(max(sum(m),b["wall_s"]+g["real_seconds"])+1))' "$d") || exit 3
limit=$((7200-used-2100-85))
if (( limit > 3200 )); then limit=3200; fi
if (( limit < 480 )); then exit 4; fi
printf 'prior_s %s\nlimit_s %s\ncomparison_and_official_reserve_s %s\n' "$used" "$limit" 2100 >"$d/ppo-wall-plan.txt"
started=$SECONDS
timeout --signal=INT --kill-after=20s "$((limit+10))s" xvfb-run -a python -u "$d/ppo_run.py" --steps 4096 --seconds "$limit" 2>&1 | tee "$d/ppo.log"
code=${PIPESTATUS[0]}
printf 'ppo %s\n' "$((SECONDS-started))" >>"$d/real-wall.tsv"
printf '%s\n' "$code" >"$d/ppo-exit.txt"
exit "$code"
