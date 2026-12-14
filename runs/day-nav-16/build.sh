set -e
cd /home/lenovo/projects/Homework2-MC
export JAVA_HOME=$HOME/miniconda3/envs/mc PATH=$HOME/miniconda3/envs/mc/bin:/usr/local/bin:/usr/bin:/bin PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2 MC_RL_WALK_TURNS=1
d=runs/day-nav-16; p=$d/run/000-survive_day-86243; src=$d/run/source; e=/mnt/e/Homework2-MC/$d

test -s "$d/paired.log" && grep -q "Paired rows by split" "$d/paired.log" || exit 4
sha256sum --quiet -c "$d/protected.sha256"
sha256sum --quiet -c "$d/frozen.sha256"
for f in "$src"/*.py;do name=$(basename "$f"); if test -f mc_rl/"$name";then cmp "$f" "mc_rl/$name";else cmp "$f" "scripts/$name";fi;done
python "$d/stats.py" > "$d/stats.log"
{ python "$d/quality_view.py" && python "$d/narrate.py"; } > "$d/viewer.log" 2>&1 || { tail -12 "$d/viewer.log";exit 1; }
tail -1 "$d/viewer.log"
python "$d/verify.py" > "$d/verify.log" 2>&1 || { tail -14 "$d/verify.log";exit 5; }
tail -1 "$d/verify.log"
mkdir -p "$e/run/000-survive_day-86243"
cp -r "$src" "$d/run/manifest.json" "$e/run/"
cp -r "$p"/{final_pov.npy,job.json,result.json,trace.jsonl,replays} "$e/run/000-survive_day-86243/"
cp -r "$d"/{jobs.json,frozen.sha256,protected.sha256,start.txt,end.txt,preview.py,preview.log,quality_view.py,quality_template.html,viewer-frames,QUALITY.html,viewer.log,live.log,paired.log,narrate.py,stats.py,observed.json,verify.py,verify.log,launch.sh,build.sh} "$e/"
cp "$d/NARRATED.html" "$e/.narration.tmp"
mv "$e/.narration.tmp" "$e/NARRATED.html"
date +%T
