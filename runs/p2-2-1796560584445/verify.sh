set -eu
d="runs/$1"
git diff --check
git diff --exit-code HEAD -- survive_day mc_rl/tasks.py
if git diff --no-index -- /dev/null scripts/collect_human.py >"$d/collect-human.patch"; then true; else test "$?" = 1; fi
git apply --reverse --check "$d/collect-human.patch"
python3 -m py_compile scripts/collect_human.py "$d/fragment_study.py" "$d/pilot_bc.py" "$d/bench_real.py"
test -s "$d/bench-1/result.json"
test -s "$d/bench-2/result.json"
test -s "$d/capture-minerl/result.json"
test -s "$d/offline-pilot.json"
test -s "$d/verified-fragments.npz"

