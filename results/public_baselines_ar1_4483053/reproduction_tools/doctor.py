#!/usr/bin/env python3
"""Read-only checks; compatible with Python 3.8. Does not start Minecraft."""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import warnings

WHEEL_SHA = '23cc9124b72fcb6641a8666174aabac4b98f73ece37645e16193f272770c205d'
PIN = '4483053e289172e24d44cd0b036e087dd7582ebb'

def command(args):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=15)
        return {'code': r.returncode, 'text': (r.stdout + r.stderr).strip()[:3000]}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {'code': -1, 'text': str(e)}

def inspect(repo=None, wheel=None):
    data = {'python': sys.version, 'executable': sys.executable,
            'system': platform.system(), 'machine': platform.machine(),
            'cpu_count': os.cpu_count(), 'checks': [], 'packages': {}}
    def check(name, okay, detail):
        data['checks'].append({'name': name, 'ok': bool(okay), 'detail': detail})
    check('Linux x86_64', sys.platform.startswith('linux') and platform.machine() in ('x86_64', 'AMD64'), platform.platform())
    check('Python 3.8', sys.version_info[:2] == (3, 8), platform.python_version())
    for pkg, want in [('minerl', '0.4.4'), ('gym', '0.17.3'), ('numpy', None), ('torch', None), ('matplotlib', None)]:
        try:
            version = importlib.metadata.version(pkg)
            importlib.import_module(pkg)
            data['packages'][pkg] = version
            check(pkg, want is None or version == want, version)
        except Exception as e:
            data['packages'][pkg] = None
            check(pkg, False, '{}: {}'.format(type(e).__name__, e))
    try:
        import numpy as np
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            compatible = all(getattr(np, name, None) is value for name, value in [('bool', bool), ('int', int), ('float', float)])
        check('MineRL NumPy compatibility', compatible, 'np.bool/int/float aliases; run scripts/install_compat.py in the selected environment if missing')
    except ImportError:
        pass
    java = command(['java', '-version'])
    check('Java 8', java['code'] == 0 and 'version "1.8.' in java['text'], java['text'])
    for name in ['Xvfb', 'xvfb-run', 'xauth', 'xrandr']:
        check(name, bool(shutil.which(name)), shutil.which(name) or 'not installed')
    if shutil.which('xvfb-run') and shutil.which('xrandr'):
        display = command(['xvfb-run', '-a', 'xrandr', '--query'])
        check('Xvfb display modes', display['code'] == 0 and ' connected' in display['text'], display['text'])
    if repo:
        repo = Path(repo).expanduser().resolve()
        data['repo'] = str(repo)
        revision = command(['git', '-C', str(repo), 'rev-parse', 'HEAD'])
        check('Repository revision', revision['code'] == 0 and revision['text'] == PIN, revision['text'])
        check('Course entry point', (repo / 'scripts/mcrl.py').is_file(), str(repo / 'scripts/mcrl.py'))
    if wheel:
        wheel = Path(wheel).expanduser().resolve()
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest() if wheel.is_file() else 'missing'
        data['wheel'] = {'path': str(wheel), 'sha256': digest}
        check('Course wheel SHA256', digest == WHEEL_SHA, digest)
    try:
        import psutil
        data['memory_gib'] = round(psutil.virtual_memory().total / 1024**3, 2)
        data['free_memory_gib'] = round(psutil.virtual_memory().available / 1024**3, 2)
    except ImportError:
        pass
    data['ready'] = all(c['ok'] for c in data['checks'])
    return data

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo')
    p.add_argument('--wheel')
    p.add_argument('--out')
    a = p.parse_args()
    data = inspect(a.repo, a.wheel)
    if a.out:
        target = Path(a.out).expanduser(); target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0 if data['ready'] else 2

if __name__ == '__main__':
    sys.exit(main())
