#!/usr/bin/env bash
# One computer, one fixed queue. No training and no upload.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
case "${1:-}" in A|B|C) m=$1 ;; *) echo '用法 bash batch01.sh A 或 B 或 C' >&2; exit 2;; esac
test "$#" = 1
out="results/$m"
mkdir -p "$out"
exec 8>results/.batch.lock
flock -n 8 || { echo '本目录已有采集进程'; exit 3; }
export PYTHONDONTWRITEBYTECODE=1
bash team.sh check "$m"
if [[ -f "$out/jobs.json" ]] && grep -q '64e15d714b6d' "$out/jobs.json"; then
    echo "检测到旧版已采目录。请在新目录解压并按说明导入，勿覆盖旧结果。" >&2
    exit 1
fi
echo "实时进度 $PWD/$out/PROGRESS.html"
state() { printf '%s\n' "$1" > "$out/.state"; mv "$out/.state" "$out/batch.state"; }
if [[ -e "$out/STOP_AFTER_MAP" ]]; then echo "暂停中，请先改名 STOP_AFTER_MAP"; exit 0; fi
state running
python -u board01.py "$m" "$$" >> "$out/board.log" 2>&1 &
board=$!
finish() {
    result=$?
    trap - EXIT
    if (( result )); then state interrupted
    elif [[ -e "$out/STOP_AFTER_MAP" ]]; then state paused
    else state finished; fi
    wait "$board" || { echo "请检查 $out/board.log"; exit 4; }
    exit "$result"
}
trap finish EXIT
for phase in pilot rest verify; do
    [[ ! -e "$out/STOP_AFTER_MAP" ]] || break
    bash team.sh "$phase" "$m" 2>&1 | tee -a "$out/run.log"
done
