set -eu
d="runs/$1"
test -f "$d/table-live-retest/summary.json"
test -f "$d/eat-followup/summary.json"
"$HOME/miniconda3/envs/mc/bin/python" "$d/summarize_real.py" >"$d/real-audit.log"
head -n 1 "$d/real-audit.log"
python3 "$d/finalize_p21.py" >"$d/report-result.log"
git diff --check
git apply --reverse --check "$d/p2-1-vs-p2.patch"
git diff --exit-code HEAD -- survive_day mc_rl/tasks.py tests
git apply --stat "$d/p2-1-vs-p2.patch"
test -s P2_1_ANALYSIS.md
test -s PROJECT_STATUS.md
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then
    printf 'WARNING real processes still active\n' >&2
    exit 1
fi

