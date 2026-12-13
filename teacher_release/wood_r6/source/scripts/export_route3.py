"""Build matched 128/64 datasets from completed Route 3 episodes; no game required."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.collect_route3 import NAMES, encode, save, sha, validate
from mc_rl.features import vectorize
from mc_rl.macros import action_mask, MACROS, LEGACY_COUNT, NUM_MACROS
from mc_rl.tasks import TASK_INDEX, TASKS


def downsample(rgb):
    # Integer 2x2 area mean, half up. No JPEG or interpolated high-resolution source.
    return ((rgb.reshape(64, 2, 64, 2, 3).sum(axis=(1, 3), dtype=np.uint16) + 2) // 4).astype(np.uint8)


def evidence(r):
    a, b = r['before'], r['after']
    events = [key for key in ('log', 'planks', 'stick', 'crafting_table', 'wooden_pickaxe',
                               'wooden_sword', 'meat', 'coal', 'torch') if b[key] > a[key]]
    if r['executed'] == 'place_table' and b['crafting_table'] < a['crafting_table']:
        events.append('table_consumed')
    if r['executed'] == 'place_torch' and b['torch'] < a['torch']:
        events.append('torch_inventory_drop')
    if r['executed'] == 'eat' and b['food'] > a['food'] and b['meat'] < a['meat']:
        events.append('ate')
    if r['executed'] == 'dig_down' and b['y'] < a['y'] - .5:
        events.append('descended')
    if r['executed'] == 'seal_above' and b['sealed'] > a['sealed']:
        events.append('seal_material_used')
        if 'sealed' in r['milestones']:
            events.append('seal_milestone')
    if (r['executed'] == 'seal_above' and b['sealed'] > a['sealed']
            and a['sky'] > .5 and b['sky'] < .5):
        events.append('cover_observed')
    return events


def annotate(rows):
    # Result windows are review candidates, never automatic proof of visible intent.
    events = [evidence(r) for r in rows]
    for i, row in enumerate(rows[:-1]):
        before = row['before']
        after = row['after']
        settled = rows[i+1]['after']
        if ('torch_inventory_drop' in events[i] and before['sealed'] >= 1
                and after['light'] > before['light'] and settled['light'] > before['light']
                and settled['torch'] < before['torch']):
            events[i].append('shelter_lit')
    previous, streak = None, 0
    for i, r in enumerate(rows):
        action = r['executed']
        streak = streak + 1 if previous == action else 1
        previous = action
        future = next((j for j in range(i, min(len(rows), i+9)) if events[j]), None)
        if not r['legal'] or action == 'noop':
            quality = 'reject'
        elif events[i]:
            quality = 'outcome'
        elif action.startswith(('craft_', 'place_', 'seal_', 'eat')):
            quality = 'check_delay_or_failure'
        elif action == 'sneak' and streak > 2:
            quality = 'repeated_wait'
        elif future is not None:
            quality = 'context_review'
        else:
            quality = 'unconfirmed'
        yield dict(row=i, action=action, evidence=events[i], window_end=future, quality=quality)


def export(folder, dest, approved=None):
    result = json.loads((folder/'result.json').read_text())
    job = result['job']
    validate([job])
    manifest = json.loads((folder.parent/'manifest.json').read_text())
    names = tuple(manifest['macros'])
    count = len(names)
    contract = manifest.get('action_contract', 'legacy33')
    repeat = manifest.get('repeat', 8)
    if (count not in (LEGACY_COUNT, 45, NUM_MACROS) or names != MACROS[:count]
            or (count == 45 and contract != 'visual45-fine1-v1')
            or (count == NUM_MACROS and contract != 'visual47-scan3-v2')
            or (count == LEGACY_COUNT and contract != 'legacy33')
            or repeat != (8 if count == LEGACY_COUNT else 2)
            or job not in manifest['jobs'] or manifest['native'] != 128):
        raise ValueError('Wrong source contract')
    trace = folder/'trace.jsonl'
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    if not rows or len(rows) != result['rows'] or sha(trace) != result['trace_sha']:
        raise ValueError('Incomplete or changed trace')
    if approved is not None and (not approved or not set(approved) <= set(range(len(rows)))):
        raise ValueError('Review must contain valid row IDs')
    dest.mkdir(parents=True)
    audit = list(annotate(rows))
    chosen, samples = [], []
    digest = hashlib.sha256()
    with np.load(folder/'replays/teacher.npz') as replay:
        frames = replay['frames']
    if len(frames) != len(rows)+1 or not np.array_equal(frames[-1], np.load(folder/'final_pov.npy')):
        raise ValueError('Missing terminal frame')
    for i, r in enumerate(rows):
        path = folder/'raw'/f'{i:06d}.npz'
        digest.update(bytes.fromhex(sha(path)))
        with np.load(path) as data:
            x = {k: data[k] for k in ('pov','vec','mask','labels','groups','env_mask')}
        a = r['before']
        v = vectorize(a, TASK_INDEX[job['task']], len(TASKS))
        m = action_mask(a)[:count].copy()
        if not np.array_equal(m, x.pop('env_mask')):
            raise ValueError(f'Environment mask mismatch {i}')
        if a['pitch'] == 0:
            m[names.index('look_level')] = False
        label = int(x['labels'])
        proposed = names.index(r['proposal'])
        if (i != r['row'] or (i and rows[i-1]['after'] != a)
                or int(x['groups']) != job['seed'] or x['pov'].shape != (128,128,3)
                or x['pov'].dtype != np.uint8 or not np.array_equal(x['pov'], frames[i])
                or not np.array_equal(v, x['vec']) or not np.array_equal(m, x['mask'])
                or bool(m[proposed]) != r['legal'] or label != (proposed if r['legal'] else -1)
                or r['executed'] != (r['proposal'] if r['legal'] else 'noop')):
            raise ValueError(f'Alignment failure at {i}')
        if approved is not None and i not in approved:
            continue
        if audit[i]['quality'] == 'reject':
            if approved is not None:
                raise ValueError(f'Rejected row {i}')
            continue
        chosen.append(i)
        samples.append(x)
    # Candidate intervals never replace full trajectories. Keep their source indices.
    segments = []
    for end, entry in enumerate(audit):
        if not entry['evidence']:
            continue
        start = max(0, end-8)
        if segments:
            start = max(start, segments[-1]['end']+1)
        segments.append(dict(start=start, end=end, evidence=entry['evidence'],
                             review_required=True))
    save(dest/'segments.json', segments)
    (dest/'audit.jsonl').write_text(''.join(encode(r)+'\n' for r in audit))
    hashes = {}
    if samples:
        arr = {k: np.stack([s[k] for s in samples]) for k in samples[0]}
        for size in (128,64):
            if size == 64:
                arr['pov'] = np.stack([downsample(x) for x in arr['pov']])
            path = dest/f'demo-{size}.npz'
            np.savez_compressed(path, **arr, row_ids=np.asarray(chosen))
            hashes[path.name] = sha(path)
    summary = dict(source=str(folder), job=job, trace_sha=result['trace_sha'],
                   action_count=count, action_names=names, action_contract=contract, repeat=repeat,
                   source_manifest_sha=sha(folder.parent/'manifest.json'), raw_digest=digest.hexdigest(),
                   selection='legal_unreviewed' if approved is None else 'reviewed',
                   row_ids=chosen, files=hashes, rows=len(chosen),
                   actions={name:sum(rows[i]['executed']==name for i in chosen) for name in names},
                   quality=Counter(r['quality'] for r in audit),
                   evidence=Counter(e for r in audit for e in r['evidence']))
    save(dest/'index.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--review', type=Path, help='JSON mapping episode folder names to approved 0-based row IDs')
    args = p.parse_args()
    review = json.loads(args.review.read_text()) if args.review else None
    folders = sorted(f.parent for f in args.batch.glob('*/result.json'))
    if not folders or (review is not None and (not review or not set(review) <= {f.name for f in folders})):
        p.error('Missing completed episodes or invalid review keys')
    args.out.mkdir(parents=True)
    reports = []
    for f in folders:
        if review is not None and f.name not in review:
            continue
        s = export(f, args.out/f.name, None if review is None else review[f.name])
        reports.append(s)
        print(f.name, s['rows'], s['quality'], s['evidence'])
    save(args.out/'summary.json', reports)


if __name__ == '__main__':
    main()
