#!/usr/bin/env python3
"""Find existing WSL Python/Conda installations without changing anything."""
import glob
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

home = Path.home()
candidates = [sys.executable]
for root in ['miniconda3', 'anaconda3', 'miniforge3', 'mambaforge', 'miniconda3_baselines']:
    candidates.append(str(home / root / 'bin/python'))
    candidates += glob.glob(str(home / root / 'envs/*/bin/python'))
snippet = "import sys,json,importlib.metadata as m; d={'python':sys.version.split()[0],'path':sys.executable};\nfor n in ['minerl','gym','torch','numpy']:\n try:d[n]=m.version(n)\n except m.PackageNotFoundError:d[n]=None\nprint(json.dumps(d))"
results = []
for exe in dict.fromkeys(candidates):
    if not Path(exe).is_file():
        continue
    try:
        r = subprocess.run([exe, '-c', snippet], capture_output=True, text=True, timeout=20)
        if r.returncode == 0:
            results.append(json.loads(r.stdout.strip().splitlines()[-1]))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
wheels = []
patterns = [str(home / '*.whl'), str(home / 'Downloads/*.whl'), '/mnt/c/Users/*/Downloads/minerl*.whl', '/mnt/d/Downloads/minerl*.whl', '/mnt/e/Homework2-MC/materials/minerl*.whl']
for pattern in patterns:
    for item in glob.glob(pattern):
        if Path(item).name == 'minerl-0.4.4-cp38-cp38-linux_x86_64.whl':
            wheels.append(item)
data = {'system': platform.platform(), 'machine': platform.machine(), 'python_environments': results,
        'course_wheel_candidates': list(dict.fromkeys(wheels)), 'read_only': True}
try:
    mem = {line.split(':',1)[0]: int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.split(':',1)[0] in ('MemTotal','MemAvailable')}
    data['wsl_memory_gib'] = {k: round(v/1024**2,2) for k,v in mem.items()}
except (OSError, ValueError):
    pass
print(json.dumps(data, ensure_ascii=False, indent=2))
if any(r.get('minerl') == '0.4.4' and r['python'].startswith('3.8.') for r in results):
    print('\n发现已有Python3.8/MineRL0.4.4环境，先复用并检查，不必重新找wheel。')
elif wheels:
    print('\n发现课程wheel候选，安装前由setup.sh校验SHA256。')
else:
    print('\n没有发现已装MineRL或常用目录中的课程wheel。请从已找到的课程微信群分享链接下载指定wheel，复制到Ubuntu家目录后安装。')
