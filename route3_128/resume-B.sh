#!/usr/bin/env bash
# Run from the new package. Optional argument is the old results/B path.
set -euo pipefail
if (( $# > 1 )); then echo '用法 bash resume-B.sh [03版的results/B目录]' >&2; exit 2; fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
src=${1:-"$here/../MC-Team01-canopy03/results/B"}
if [[ ! -f "$src/jobs.json" ]]; then
    echo "未找到 03 版前四局。请使用 bash resume-B.sh /旧目录/results/B 。未开始采集。" >&2
    exit 2
fi
src=$(cd -- "$src" && pwd -P)
cd -- "$here"
bash team.sh resume03 B "$src" 4
exec bash batch01.sh B
