#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ $# -ge 1 && $# -le 2 && $1 =~ ^[ABC]$ ]] || { echo '用法 bash batch03.sh A|B|C [check|pilot|all|verify|pack|test]';exit 2; }
m=$1
mode=${2:-all}
unset PYTHONOPTIMIZE MC_RL_WALK_TURNS MC_TEAM_MIRROR
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/../src:$PWD/../runner:$PWD/.." OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c plan.sha256
sha256sum --quiet -c ref.sha256
(cd .. && sha256sum --quiet -c frozen.sha256)
case "$mode" in
  check) exec python -u queue03.py check "$m" ;;
  test) exec python -u -m unittest -v test_queue03 ;;
  all|pilot|verify|pack) ;;
  *) echo "不支持的模式 $mode"; exit 2 ;;
esac
out="results/$m"
mkdir -p "$out"
exec 8>results/.batch.lock
flock -n 8 || { echo "本包正在工作";exit 3; }
if [[ "$mode" == verify || "$mode" == pack ]];then exec python -u queue03.py "$mode" "$m";fi
if [[ -e "$out/STOP_AFTER_MAP" ]];then echo '暂停中，请先改名 STOP_AFTER_MAP';exit 0;fi
exec 7>"$HOME/.mc-route3-team03.lock"
flock -n 7 || { echo "本用户已启动第三批采集"; exit 3; }
if pgrep -u "$(id -u)" -x java >/dev/null;then echo '检测到 Java 进程，请先确认其他任务是否结束。';exit 3;fi
python -u queue03.py check "$m"
state(){ printf '%s\n' "$1" > "$out/.state";mv "$out/.state" "$out/batch.state"; }
state running
python -u board03.py "$m" "$$" >> "$out/board.log" 2>&1 &
board=$!
finish(){
    result=$?
    trap - EXIT
    if ((result)); then state interrupted
    elif [[ -e "$out/STOP_AFTER_MAP" ]];then state paused
    elif [[ "$mode" == pilot ]];then state pilot_done
    else state finished;fi
    wait "$board" || { echo "请检查 $out/board.log";exit 4; }
    exit "$result"
}
trap finish EXIT
echo "本地实时进度和逐局回放 $PWD/$out/PROGRESS.html"
xvfb-run -a python -u queue03.py "$mode" "$m" 2>&1 | tee -a "$out/run.log"
if [[ "$mode" == all && ! -e "$out/STOP_AFTER_MAP" ]];then
    state checking
    python -u queue03.py verify "$m" 2>&1 | tee -a "$out/run.log"
fi
