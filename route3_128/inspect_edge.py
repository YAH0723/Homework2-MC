"""Inspect a recorded pre-action terrain grid without starting Minecraft."""
import argparse
import base64
import gzip
import json
import sys
import zlib
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'src'))
from mc_rl.day_safety import _dry_exit, exposed, shelf_stop
from mc_rl.terrain import Terrain
from mc_rl.privileged import GRID_CELLS


def inspect(path, step):
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf-8') as f:
        q = next((row for row in map(json.loads, f) if row['step'] == step), None)
    if q is None or not q.get('edge', {}).get('grid8'):
        raise ValueError('该步没有记录脚底局部网格，请选择包含 grid8 的动作')
    s = {k: q[k + '_before'] for k in ('x', 'y', 'z', 'yaw')}
    grid = zlib.decompress(base64.b64decode(q['edge']['grid8']))
    if len(grid) != GRID_CELLS:
        raise ValueError('局部网格长度不匹配')
    t = Terrain(s, list(grid))
    if list(t.origin) != q['edge']['origin']:
        raise ValueError('当前位置和日志不一致')
    print('原始决策', step, '起始刻', q['start'], q['phase'], q['action'])
    print('中心格', t.origin, '边缘支撑', t.rim, '中心下方', exposed(t, *t.origin))
    print('原记录拦截', q['goal_stride'].get('veto_risk'))
    offsets = range(-165, 181, 15)
    print('当前代码可通过平地离开检查的相对角度', [k for k in offsets if _dry_exit(t, s, k)])
    print('可依靠实墙限位走回支撑格的相对角度', [k for k in offsets if shelf_stop(t, s, k)])
    print('仅回放局部地形判定，不预测玩家落点。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, nargs='?',
                        default=root / 'evidence/batch/42891804/decisions.jsonl.gz')
    parser.add_argument('--step', type=int, default=1158)
    args = parser.parse_args()
    inspect(args.path, args.step)
