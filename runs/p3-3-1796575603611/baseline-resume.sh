set -uo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 2; fi
used=$(python -c 'import json,sys,pathlib as p; d=p.Path(sys.argv[1]); m=sum(int(v.split()[1]) for v in (d/"real-wall.tsv").read_text().splitlines()); f=lambda q,k: json.loads((d/q).read_text()).get(k,0) if (d/q).exists() else 0; t=sum(f(q,k) for q,k in [("baseline/summary.json","wall_s"),("dagger/result.json","real_seconds"),("ppo/result.json","seconds")]); print(int(max(m,t)+1))' "$d") || exit 3
limit=$((7200-used-2080-80))
if (( limit > 1350 )); then limit=1350; fi
if (( limit < 150 )); then exit 4; fi
started=$SECONDS
timeout --signal=INT --kill-after=20s "${limit}s" xvfb-run -a python -u "$d/survival.py" --phase baseline-cont --seconds "$((limit-20))" 2>&1 | tee "$d/baseline-cont.log"
code=${PIPESTATUS[0]}
printf 'baseline_cont %s\n' "$((SECONDS-started))" >>"$d/real-wall.tsv"
printf '%s\n' "$code" >"$d/baseline-cont-exit.txt"
exit "$code"
