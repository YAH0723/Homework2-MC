set -uo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 2; fi
used=$(python -c 'import json,sys,pathlib as p; d=p.Path(sys.argv[1]); m=sum(int(v.split()[1]) for v in (d/"real-wall.tsv").read_text().splitlines()); f=lambda q,k: json.loads((d/q).read_text()).get(k,0) if (d/q).exists() else 0; t=sum(f(q,k) for q,k in [("baseline/summary.json","wall_s"),("dagger/result.json","real_seconds"),("ppo/result.json","seconds"),("comparison/summary.json","wall_s")]); print(int(max(m,t)+1))' "$d") || exit 3
limit=$((7200-used-1350))
if (( limit > 1150 )); then limit=1150; fi
if (( limit < 460 )); then exit 4; fi
started=$SECONDS
timeout --signal=INT --kill-after=20s "${limit}s" xvfb-run -a python -u "$d/survival.py" --phase comparison2 --seconds "$((limit-25))" 2>&1 | tee "$d/comparison2.log"
code=${PIPESTATUS[0]}
printf 'comparison2 %s\n' "$((SECONDS-started))" >>"$d/real-wall.tsv"
printf '%s\n' "$code" >"$d/comparison2-exit.txt"
exit "$code"
