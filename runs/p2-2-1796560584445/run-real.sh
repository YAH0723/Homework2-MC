set -e
d="runs/$1"
mode="$2"
shift 2
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
if pgrep -u "$(id -u)" -x 'java|Xvfb' >/dev/null; then
    printf 'Live Minecraft/Xvfb processes exist\n' >&2
    exit 1
fi
case "$mode" in
    bench) exec timeout --signal=INT --kill-after=30s 440s xvfb-run -a python -u "$d/bench_real.py" "$1" "$d/bench-$1" ;;
    capture) exec timeout --signal=INT --kill-after=20s 170s xvfb-run -a python -u "$d/capture_smoke.py" minerl ;;
esac

