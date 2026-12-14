set -e
cd /home/lenovo/projects/Homework2-MC
export JAVA_HOME=$HOME/miniconda3/envs/mc PATH=$HOME/miniconda3/envs/mc/bin:/usr/local/bin:/usr/bin:/bin PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2 MC_RL_WALK_TURNS=1 LIBGL_ALWAYS_SOFTWARE=1
d=runs/day-nav-16; p=$d/run/000-survive_day-86243; src=$d/run/source; e=/mnt/e/Homework2-MC/$d

test ! -e "$d/run"
date -Iseconds > "$d/start.txt"
sha256sum --quiet -c "$d/frozen.sha256"
xvfb-run -a -s "-screen 0 1024x768x24 -nolisten tcp" python -u -m scripts.collect_route3 --jobs "$d/jobs.json" --out "$d/run" --limit 3100 > "$d/live.log" 2>&1 || { tail -32 "$d/live.log";exit 1; }
date -Iseconds > "$d/end.txt"
python -m scripts.check_route3 "$d/run/paired" > "$d/paired.log" 2>&1 || { tail -22 "$d/paired.log";exit 2; }
cat "$d/paired.log"
sha256sum --quiet -c "$d/protected.sha256"
sha256sum --quiet -c "$d/frozen.sha256"
