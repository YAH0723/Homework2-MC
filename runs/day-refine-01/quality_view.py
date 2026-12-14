"""Build the offline viewer for a collection of Route 3 episodes."""
import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from mc_rl.features import (APPENDED_MEAT_ITEMS, EXTRA_NAMES, VECTOR_HAND_ITEMS, TABLE_MEMORY_NAMES,
                            VECTOR_INVENTORY_ITEMS, VECTOR_NAMES)
from mc_rl.macros import MACROS
from mc_rl.tasks import ALL_TASK_NAMES, TASK_NAMES
from scripts.export_route3 import downsample
from survive_day.constants import DAY_COMPLETION_STEPS, INVENTORY_ITEMS, MAX_EPISODE_STEPS

HERE = Path(__file__).resolve().parent
VITALS = ('life', 'food', 'saturation', 'air', 'hand', 'ticks', 'sun', 'sky', 'light',
          'x', 'y', 'z', 'yaw', 'pitch', 'sealed', 'table_near', 'stuck', 'alive')
STATE = (*VITALS, *INVENTORY_ITEMS)
FEATURES = (
    *(name for name, _ in VECTOR_NAMES), 'yaw_sin', 'yaw_cos',
    *(f'inventory.{name}' for name in VECTOR_INVENTORY_ITEMS),
    *(f'hand.{name}' for name in VECTOR_HAND_ITEMS),
    *(f'task.{name}' for name in TASK_NAMES), *EXTRA_NAMES,
    *(f'task.{name}' for name in ALL_TASK_NAMES[len(TASK_NAMES):]),
    *(f'inventory.{name}' for name in APPENDED_MEAT_ITEMS), *TABLE_MEMORY_NAMES,
)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def relative(path, root):
    return Path(os.path.relpath(path, root)).as_posix()


def sheets(frames, size, dest, name):
    """Write groups of 64 lossless frames to keep the HTML and file count small."""
    paths = []
    for start in range(0, len(frames), 64):
        grid = np.zeros((size * 8, size * 8, 3), dtype=np.uint8)
        for i, frame in enumerate(frames[start:start + 64]):
            y, x = divmod(i, 8)
            grid[y*size:(y+1)*size, x*size:(x+1)*size] = frame if size == 128 else downsample(frame)
        path = dest / f'{name}-{size}-{start // 64:03d}.png'
        Image.fromarray(grid).save(path)
        paths.append(path)
    return paths


def episode(folder, root, artwork, kept, candidate, world_counts, keep_counts):
    result = json.loads((folder / 'result.json').read_text())
    job = result['job']
    trace = folder / 'trace.jsonl'
    trace_sha = hashlib.sha256(trace.read_bytes()).hexdigest()
    if trace_sha != result['trace_sha']:
        raise ValueError(f'Trace hash mismatch in {folder}')
    trace_rows = read_rows(trace)
    replay = folder / 'replays/teacher.npz'
    with np.load(replay) as data:
        frames = data['frames']
    if len(frames) != len(trace_rows) + 1 or len(trace_rows) != result['rows']:
        raise ValueError(f'Frame count mismatch in {folder}')
    if not np.array_equal(frames[-1], np.load(folder / 'final_pov.npy')):
        raise ValueError(f'Final frame mismatch in {folder}')

    rows = []
    for i, row in enumerate(trace_rows):
        index = kept.get((trace_sha, i))
        action = row['executed']
        if job['split'] == 'train':
            world_counts[action] += 1
        with np.load(folder / 'raw' / f'{i:06d}.npz') as data:
            pov, vec, mask = data['pov'], data['vec'], data['mask']
            label = int(data['labels'])
            if (row['row'] != i or int(data['groups']) != job['seed']
                    or vec.shape != (len(FEATURES),) or mask.shape != (len(MACROS),)
                    or not np.array_equal(pov, frames[i])
                    or (row['legal'] and (not 0 <= label < len(MACROS) or not mask[label]
                                         or MACROS[label] != action))):
                raise ValueError(f'Alignment error at {folder}:{i}')
            if index is not None:
                keep_counts[action] += 1
                for name, value in (('pov', pov), ('vec', vec), ('mask', mask), ('labels', label)):
                    np.testing.assert_array_equal(value, candidate[name][index])
            before = [row['before'].get(key) for key in STATE]
            after = [row['after'].get(key) for key in STATE]
            audit = row.get('audit', {})
            rows.append(dict(action=action, keep=index, before=before, after=after,
                             stage=audit.get('day_stage'), reason=audit.get('day_reason'),
                             milestones=row['milestones'], vec=vec.tolist(),
                             legal=np.flatnonzero(mask).tolist(), label=label))
    tag = f'{folder.parent.name}-{folder.name}'
    return dict(id=relative(folder, root), **job, rows=rows, result=result['episode'],
                stop=result['stop'],
                image={size: [relative(p, root) for p in sheets(frames, size, artwork, tag)]
                       for size in (64, 128)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?', default=HERE)
    args = p.parse_args()
    root = args.root.resolve()
    candidate_dir = root / 'candidate'
    kept = {}
    candidate = None
    if candidate_dir.exists():
        kept = {(row['trace_sha'], row['row']): i
                for i, row in enumerate(read_rows(candidate_dir / 'rows.jsonl'))}
        with np.load(candidate_dir / 'demo-128.npz') as data:
            candidate = dict(data)
    artwork = root / 'viewer-frames'
    artwork.mkdir(exist_ok=True)
    world_counts, keep_counts = Counter(), Counter()
    folders = sorted(p.parent for p in root.glob('*/[0-9]*/result.json'))
    eps = [episode(f, root, artwork, kept, candidate, world_counts, keep_counts) for f in folders]
    if not eps or sum(keep_counts.values()) != len(kept):
        raise ValueError('Missing completed episodes or candidate rows')
    data = dict(episodes=eps, counts=world_counts, kept=keep_counts, state=STATE,
                features=FEATURES, macros=MACROS, day=MAX_EPISODE_STEPS,
                completion=DAY_COMPLETION_STEPS)
    html = (HERE / 'quality_template.html').read_text().replace(
        '/*DATA*/', json.dumps(data, separators=(',', ':'), ensure_ascii=False))
    tmp = root / 'QUALITY.tmp'
    tmp.write_text(html)
    tmp.replace(root / 'QUALITY.html')
    print(f'{root.name}: {len(eps)} episodes, {sum(len(e["rows"]) for e in eps)} decisions')


if __name__ == '__main__':
    main()

