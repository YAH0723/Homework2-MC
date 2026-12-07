set -euo pipefail
d="runs/$1"
test -s "$d/food-final/summary.json"
test -s "$d/locked-gate.json"
python3 "$d/inspect_independent.py" >"$d/independent-trace-diagnostics.log"
python3 "$d/summarize.py" >"$d/p3-evidence.log"
python3 "$d/format_delivery.py"
git diff --check
git diff --exit-code HEAD -- survive_day mc_rl/tasks.py tests
python3 -m py_compile "$d/p30_real.py" "$d/compare_bc.py" "$d/food_final.py" "$d/inspect_independent.py" "$d/gate.py"
test "$(sha256sum weights/policy.pt | cut -d' ' -f1)" = "168ba8dfe7f6f7c3fb632683ca3faa0a7ff36163450b4056ea636abc38b3fac6"

