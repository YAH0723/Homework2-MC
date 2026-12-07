set -eo pipefail
d="runs/$1"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
for (( i=0; i<230; i++ )); do
    if [ -f "$d/v1-focus/summary.json" ] && ! pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then
        break
    fi
    sleep 1
done
test -f "$d/v1-focus/summary.json"
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then exit 1; fi
run_real() {
    local mode="$1" script="$2" requested="$3" remaining cap
    remaining=$(python -c 'import json, sys; from pathlib import Path; print(int(3500-sum(json.loads(p.read_text())["runtime_s"] for p in Path(sys.argv[1]).glob("*/summary.json"))))' "$d")
    cap=$((remaining < requested ? remaining : requested))
    test "$cap" -ge 45
    printf 'REAL_STAGE mode=%s wall_cap_s=%s cumulative_remaining_s=%s\n' "$mode" "$cap" "$remaining"
    if [ "$script" = "p2_trials.py" ]; then
        timeout --signal=INT --kill-after=20s "${cap}s" xvfb-run -a python -u "$d/$script" "$mode" 2>&1 | tee "$d/$mode.log"
    else
        timeout --signal=INT --kill-after=20s "${cap}s" xvfb-run -a python -u "$d/$script" 2>&1 | tee "$d/$mode.log"
    fi
}
run_real v1-water-route p2_trials.py 220
run_real teacher-train p2_trials.py 920
run_real teacher-val p2_trials.py 920
python -u "$d/p2_bc.py" fit 2>&1 | tee "$d/bc-fit.log"
run_real bc-real-eval p2_bc_eval.py 650
