"""Tie all three queues to A's live capture snapshot, independently of the launcher."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE = 'c8bd282e27788bf5efcd5625171a4a2227dff58b21a19c43b5690469e07ad3d2'
# Only these host-specific entry points, CLI options and board headings differ.
LAUNCHERS = {'team.py', 'team.sh', 'board01.py', 'batch01.sh', 'start-A.sh'}


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def check_capture():
    ref = ROOT / 'A-reference.sha256'
    if digest(ref) != REFERENCE:
        raise SystemExit('A 组参考清单已改变，请重新下载树冠脱困版 03。')
    for line in ref.read_text().splitlines():
        expected, name = line.split('  ', 1)
        if name not in LAUNCHERS and digest(ROOT / name) != expected:
            raise SystemExit(f'{name} 与 A 组的采集版本不一致，停止启动。')
    return REFERENCE


def batch(machine):
    return f'Team01-{machine}-canopy03'
