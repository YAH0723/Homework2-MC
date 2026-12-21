#!/usr/bin/env bash
set -euo pipefail
if [[ ${2:-} == resume03 && $# -ge 3 && $3 != /* ]]; then
    set -- "$1" "$2" "$PWD/$3" "${@:4}"
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ $# -ge 1 && ( $# -le 2 || ${2:-} == resume03 ) && $1 =~ ^[ABC]$ ]] || { echo '用法 bash batch02.sh B [check|test|pilot|rest|verify|pack|all|resume03 旧组目录]'; exit 2; }
m=$1
mode=${2:-all}
unset PYTHONOPTIMIZE MC_RL_WALK_TURNS MC_TEAM_MIRROR
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/../src:$PWD/../runner:$PWD/.." OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
sha256sum -c --quiet plan.sha256
sha256sum -c --quiet ref.sha256
(cd .. && sha256sum -c --quiet frozen.sha256)
case "$mode" in
resume03) shift 2; exec python -u ../upgrade03.py 02 "$m" "$@";;
check) exec python -u run02.py check "$m";;
test) exec python -u test_shift.py;;
all|pilot|rest|verify|pack) ;;
*) exit 2;;
esac
out="results/$m"
mkdir -p "$out"
exec 8>results/.batch.lock
flock -n 8 || { echo "本包正在工作"; exit 3; }
if [[ "$mode" == verify || "$mode" == pack ]]; then exec python -u run02.py "$mode" "$m"; fi
if [[ -f "$out/STOP_AFTER_MAP" ]]; then echo "请先改名 STOP_AFTER_MAP 再继续";exit 0;fi
exec 7>"$HOME/.mc-route3-team02.lock"
flock -n 7 || { echo "此用户已启动第二批采集"; exit 3; }
if pgrep -u "$(id -u)" -x java >/dev/null; then echo '检测到 Java 进程，请等第一批或其他游戏退出。'; exit 3; fi
python -u run02.py check "$m"
state() { printf '%s\n' "$1" > "$out/.state"; mv "$out/.state" "$out/batch.state"; }
state running
python -u board02.py "$m" "$$" >> "$out/board.log" 2>&1 &
board=$!
finish() {
    result=$?
    trap - EXIT
    if ((result)); then state interrupted
    elif [[ -e "$out/STOP_AFTER_MAP" ]]; then state paused
    elif [[ "$mode" == pilot ]]; then state pilot_done
    else state finished; fi
    wait "$board" || { echo "请检查 $out/board.log"; exit 4; }
    exit "$result"
}
trap finish EXIT
echo "进度 $PWD/$out/PROGRESS.html"
if [[ "$mode" == all ]]; then phases=(pilot rest verify)
elif [[ "$mode" == rest ]]; then phases=(rest verify)
else phases=(pilot); fi
for phase in "${phases[@]}"; do
    [[ ! -e "$out/STOP_AFTER_MAP" ]] || break
    if [[ "$phase" == verify ]]; then python -u run02.py verify "$m" 2>&1 | tee -a "$out/run.log"
    else xvfb-run -a python -u run02.py "$phase" "$m" 2>&1 | tee -a "$out/run.log"; fi
done
