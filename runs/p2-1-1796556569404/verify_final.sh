set -euo pipefail
d="runs/$1"
export PATH="$HOME/miniconda3/envs/mc/bin:$PATH"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
{
    python "$d/regression.py"
    python -m unittest discover -s tests -v
} >"$d/regression.log" 2>&1
tail -n 6 "$d/regression.log"
write_diff() {
    if diff -u --label "a/$1" --label "b/$1" "$d/p2-baseline/${1#mc_rl/}" "$1"; then return 0; else return "$(( $? != 1 ))"; fi
}
{
    write_diff mc_rl/expert.py
    write_diff mc_rl/imitation.py
} >"$d/p2-1-vs-p2.patch"
git diff --check
git diff --exit-code HEAD -- survive_day mc_rl/tasks.py tests
git rev-parse HEAD
git status --short
sha256sum weights/policy.pt runs/stage2-route3-reviewed-1796551697216/minerl/bc/bc.pt runs/p2-1796552777103/bc/bc.pt "$d/bc_balanced_candidate.pt" | tee "$d/model-checksums.txt"

