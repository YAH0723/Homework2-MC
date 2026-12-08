#!/usr/bin/env bash
# Conda/OpenJDK activation hooks can legitimately read unset optional variables.
set -eo pipefail
BASELINES_TOOLS=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BASELINES_REPO="${2:-$HOME/projects/Homework2-MC-baselines}"
BASELINES_ENV=mc_baselines
BASELINES_PIN=4483053e289172e24d44cd0b036e087dd7582ebb
BASELINES_WHEEL="${1:-}"
if [[ -z "$BASELINES_WHEEL" || ! -f "$BASELINES_WHEEL" ]]; then
  echo '用法：bash setup.sh /完整路径/minerl-0.4.4-cp38-cp38-linux_x86_64.whl [独立仓库目录]'
  echo '如已有可用环境，请跳过安装，使用README中的复用路径。'
  exit 2
fi
mkdir -p "$BASELINES_TOOLS/setup_logs"
BASELINES_SETUP_LOG="$BASELINES_TOOLS/setup_logs/setup_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$BASELINES_SETUP_LOG") 2>&1
echo "完整安装日志：$BASELINES_SETUP_LOG"
python3 - "$BASELINES_WHEEL" <<'PY'
import hashlib,sys
from pathlib import Path
p=Path(sys.argv[1]); expected='23cc9124b72fcb6641a8666174aabac4b98f73ece37645e16193f272770c205d'
if p.name!='minerl-0.4.4-cp38-cp38-linux_x86_64.whl' or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
 raise SystemExit('课程wheel文件名或SHA256不匹配，停止安装。')
print('COURSE_WHEEL_OK')
PY
if [[ "$(uname -m)" != x86_64 ]]; then echo '课程wheel需要Linux x86_64。'; exit 2; fi
if ! command -v apt-get >/dev/null 2>&1; then
  echo '本安装脚本适用于Ubuntu/Debian。请反馈cat /etc/os-release输出。'
  exit 2
fi
BASELINES_SUDO=()
if [[ "$(id -u)" != 0 ]]; then
  if ! command -v sudo >/dev/null 2>&1; then echo '当前不是root且没有sudo，请反馈终端输出。'; exit 2; fi
  BASELINES_SUDO=(sudo)
fi
"${BASELINES_SUDO[@]}" apt-get update
"${BASELINES_SUDO[@]}" apt-get install -y build-essential git curl wget libxml2-dev libxslt1-dev gfortran libopenblas-dev xvfb xauth x11-utils x11-xserver-utils libgl1 libgl1-mesa-dri
BASELINES_CONDA_SH=''
for BASELINES_PREFIX in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge" "$HOME/miniconda3_baselines"; do
  if [[ -f "$BASELINES_PREFIX/etc/profile.d/conda.sh" ]]; then BASELINES_CONDA_SH="$BASELINES_PREFIX/etc/profile.d/conda.sh"; break; fi
done
if [[ -z "$BASELINES_CONDA_SH" ]]; then
  BASELINES_INSTALLER="$BASELINES_TOOLS/Miniconda3-latest-Linux-x86_64.sh"
  curl --fail --location --retry 3 https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh --output "$BASELINES_INSTALLER"
  bash "$BASELINES_INSTALLER" -b -p "$HOME/miniconda3_baselines"
  BASELINES_CONDA_SH="$HOME/miniconda3_baselines/etc/profile.d/conda.sh"
fi
source "$BASELINES_CONDA_SH"
if conda run -n "$BASELINES_ENV" python -c 'import sys; assert sys.version_info[:2]==(3,8)' >/dev/null 2>&1; then
  echo '复用已有mc_baselines环境。'
else
  conda create -y -n "$BASELINES_ENV" --override-channels -c conda-forge python=3.8 openjdk=8 pip
fi
conda activate "$BASELINES_ENV"
export JAVA_HOME="$CONDA_PREFIX"
export PATH="$JAVA_HOME/bin:$PATH"
python "$BASELINES_TOOLS/prepare_repo.py" --repo "$BASELINES_REPO"
python -m pip install --upgrade 'pip<25.1'
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r "$BASELINES_REPO/requirements.txt" "$BASELINES_WHEEL"
python "$BASELINES_REPO/scripts/install_compat.py"
python -m pip check
python - "$BASELINES_TOOLS/activate.sh" "$BASELINES_CONDA_SH" "$BASELINES_REPO" <<'PY'
from pathlib import Path
import shlex,sys
p=Path(sys.argv[1])
p.write_text('source '+shlex.quote(sys.argv[2])+'\nconda activate mc_baselines\nexport JAVA_HOME="$CONDA_PREFIX"\nexport PATH="$JAVA_HOME/bin:$PATH"\nexport OMP_NUM_THREADS=1\nexport MKL_NUM_THREADS=1\nexport LP_NUM_THREADS=2\nexport BASELINES_REPO='+shlex.quote(sys.argv[3])+'\n',encoding='utf-8')
PY
python "$BASELINES_TOOLS/baselines.py" doctor --repo "$BASELINES_REPO"
echo "安装完成。以后运行：source $BASELINES_TOOLS/activate.sh"
