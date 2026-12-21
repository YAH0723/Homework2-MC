"""Tie all three queues to A's live capture snapshot, independently of the launcher."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE = '2bd7a9b0ee8b8b5863cac95e69e6da758d4ac22d2aad338f29cb95ed4c21a6fc'



def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def check_capture():
    ref = ROOT / 'A-reference.sha256'
    if digest(ref) != REFERENCE:
        raise SystemExit('A 组参考清单已改变，请重新下载进食计划修复版 04。')
    for line in ref.read_text().splitlines():
        expected, name = line.split('  ', 1)
        if digest(ROOT / name) != expected:
            raise SystemExit(f'{name} 与 A 组的采集版本不一致，停止启动。')
    return REFERENCE


def batch(machine):
    return f'Team01-{machine}-canopy04'
