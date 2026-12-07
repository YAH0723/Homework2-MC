set -uo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
python -u "$d/official.py" --directed | tee "$d/protocol-directed.log" || exit 4
for ((j=0;j<3550;j++)); do
    if [[ -f "$d/ppo-exit.txt" ]] && ! pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then break; fi
    sleep 2
done
[[ -f "$d/ppo/retention.json" ]] || exit 1
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 2; fi
python "$d/choose.py" shortlist || exit 6
spent(){
    python -c 'import json,sys,pathlib as p; d=p.Path(sys.argv[1]); f=lambda q,k: json.loads((d/q).read_text()).get(k,0) if (d/q).exists() else 0; s=sum(int(x.split()[1]) for x in (d/"real-wall.tsv").read_text().splitlines()); t=sum(f(q,k) for q,k in [("baseline/summary.json","wall_s"),("dagger/result.json","real_seconds"),("ppo/result.json","seconds"),("comparison/summary.json","wall_s")]); print(int(max(s,t)+1))' "$d"
}
used=$(spent)
limit=$((7200-used-1110-70))
if (( limit > 1650 )); then limit=1650; fi
if (( limit >= 240 )); then
    started=$SECONDS
    timeout --signal=INT --kill-after=20s "${limit}s" xvfb-run -a python -u "$d/survival.py" --phase comparison --seconds "$((limit-20))" 2>&1 | tee "$d/comparison.log"
    code=${PIPESTATUS[0]}
    printf 'comparison %s\n' "$((SECONDS-started))" >>"$d/real-wall.tsv"
    printf '%s\n' "$code" >"$d/comparison-exit.txt"
fi
python "$d/choose.py" select || exit 7
for ((j=0;j<45;j++)); do
    if ! pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then break; fi
    sleep 2
done
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 3; fi
used=$(spent)
limit=$((7200-used-80))
if (( limit > 1180 )); then limit=1180; fi
if (( limit >= 100 )); then
    started=$SECONDS
    timeout --signal=INT --kill-after=20s "${limit}s" xvfb-run -a python -u "$d/official.py" --seconds "$((limit-30))" 2>&1 | tee "$d/official.log"
    code=${PIPESTATUS[0]}
    printf 'official %s\n' "$((SECONDS-started))" >>"$d/real-wall.tsv"
    printf '%s\n' "$code" >"$d/official-exit.txt"
fi
sha256sum -c "$d/immutable.sha256" | tee "$d/immutable-check.log"
git diff --exit-code -- survive_day mc_rl/tasks.py >"$d/official-after.diff"
touch "$d/finished"
