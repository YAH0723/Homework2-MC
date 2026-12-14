"""Build matched 128/64 datasets from completed Route 3 episodes; no game required."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.collect_route3 import NAMES, encode, save, sha, validate
from mc_rl.features import vectorize, vector_size, EpisodeMemory
from mc_rl.macros import ACTION_SCHEMA, LEGACY_COUNT
from mc_rl.macros import action_mask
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
                and after['sky'] < .5 and settled['sky'] < .5 and settled['torch'] < before['torch']):
            old = rows[i-1].get('audit', {}).get('torch_sealed_total', 0) if i else 0
            if ('★lit' in row.get('milestones', ()) or
                    row.get('audit', {}).get('torch_sealed_total', 0) > old):
                events[i].append('torch_placed_stable')
            if after['light'] > before['light'] and settled['light'] > before['light']:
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


def compact_wait_rows(rows, selected):
    """Subsample long uninterrupted stationary waits only. Never alter raw data."""
    keep = set(selected)
    keys = ('life','food','air','torch','meat','sealed','sky','light','hand','x','y','z')
    start = None
    for i in range(len(rows) + 1):
        r = rows[i] if i < len(rows) else None
        wait = (r is not None and r['executed'] == 'sneak' and r['legal']
                and not r.get('milestones') and r['audit'].get('day_stage') in ('daylight','wait')
                and r['audit'].get('day_reason') != 'check_light'
                and all(r['before'][k] == r['after'][k] for k in keys))
        stage = r['audit'].get('day_stage') if wait else None
        if start is not None and (not wait or stage != rows[start]['audit'].get('day_stage')):
            candidates = [j for j in range(start, i) if j in keep]
            if len(candidates) > 12:
                anchors = {candidates[j] for j in np.linspace(0, len(candidates)-1, 12, dtype=int)}
                keep.difference_update(set(candidates) - anchors)
            start = None
        if wait and start is None:
            start = i
    return keep


def export(folder, dest, approved=None, *, compact_waits=False):
    result = json.loads((folder/'result.json').read_text())
    job = result['job']
    validate([job])
    manifest = json.loads((folder.parent/'manifest.json').read_text())
    legacy = manifest['macros'] == list(NAMES[:LEGACY_COUNT])
    names = NAMES[:LEGACY_COUNT] if legacy else NAMES
    dim = 67 if legacy else vector_size()
    if (manifest['macros'] != list(names) or job not in manifest['jobs'] or manifest['native'] != 128
            or manifest.get('repeat', 8 if legacy else None) != 8
            or (not legacy and (manifest.get('action_schema') != ACTION_SCHEMA or manifest.get('vector_size') != dim))):
        raise ValueError('Wrong source contract')
    trace = folder/'trace.jsonl'
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    if not rows or len(rows) != result['rows'] or sha(trace) != result['trace_sha']:
        raise ValueError('Incomplete or changed trace')
    if approved is not None and (not approved or not set(approved) <= set(range(len(rows)))):
        raise ValueError('Review must contain valid row IDs')
    dest.mkdir(parents=True)
    audit = list(annotate(rows))
    eligible = {i for i, entry in enumerate(audit) if entry['quality'] != 'reject'}
    if approved is not None and not set(approved) <= eligible:
        raise ValueError('Rejected row in review')
    selected = eligible if approved is None else set(approved)
    keep = compact_wait_rows(rows, selected) if compact_waits else selected
    chosen, samples = [], []
    memory = EpisodeMemory()
    memory.observe(rows[0]['before'])
    digest = hashlib.sha256()
    with np.load(folder/'replays/teacher.npz') as replay:
        frames = replay['frames']
    if len(frames) != len(rows)+1 or not np.array_equal(frames[-1], np.load(folder/'final_pov.npy')):
        raise ValueError('Missing terminal frame')
    for i, entry in enumerate(audit):
        if 'torch_placed_stable' in entry['evidence']:
            # Image brightness is only a review aid. A camera turn can change it too.
            entry['mean_rgb_before_after_settled'] = [round(float(frame.mean()), 2)
                                                       for frame in frames[i:i+3]]
    for i, r in enumerate(rows):
        path = folder/'raw'/f'{i:06d}.npz'
        digest.update(bytes.fromhex(sha(path)))
        with np.load(path) as data:
            x = {k: data[k] for k in ('pov','vec','mask','labels','groups','env_mask')}
        a = r['before']
        v = vectorize(a, TASK_INDEX[job['task']], len(TASKS))[:dim]
        m = action_mask(a)[:len(names)].copy()
        if not np.array_equal(m, x.pop('env_mask')):
            raise ValueError(f'Environment mask mismatch {i}')
        if a['pitch'] == 0:
            m[NAMES.index('look_level')] = False
        label = int(x['labels'])
        proposed = names.index(r['proposal'])
        if (i != r['row'] or (i and rows[i-1]['after'] != a)
                or int(x['groups']) != job['seed'] or x['pov'].shape != (128,128,3)
                or x['pov'].dtype != np.uint8 or not np.array_equal(x['pov'], frames[i])
                or not np.array_equal(v, x['vec']) or not np.array_equal(m, x['mask'])
                or bool(m[proposed]) != r['legal'] or label != (proposed if r['legal'] else -1)
                or r['executed'] != (r['proposal'] if r['legal'] else 'noop')):
            raise ValueError(f'Alignment failure at {i}')
        # Rebuild estimates from the complete timeline, before selecting samples.
        # No privileged fields or future states are used for the current vector.
        state = dict(a, stuck=float(memory.stuck), table_near=float(memory.table_near(a)),
                     table_offset=memory.table_offset(a))
        if not legacy and not np.array_equal(vectorize(state, TASK_INDEX[job['task']]), v):
            raise ValueError(f'Memory mismatch {i}')
        b = r['after']
        if r['executed'] == 'place_table' and b['crafting_table'] < a['crafting_table']:
            memory.place_table(a)
        memory.observe(b, previous=a, macro=r['executed'])
        if i not in keep:
            continue
        if legacy and compact_waits:
            x['vec'] = vectorize(state, TASK_INDEX[job['task']])
            # Rebuild the two potentially changed table-dependent mask entries.
            new_mask = action_mask(state)[:len(names)].copy()
            if state['pitch'] == 0:
                new_mask[names.index('look_level')] = False
            if not new_mask[label]:
                raise ValueError(f'Review incompatible historical label {i}')
            x['mask'] = new_mask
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
        if not legacy:
            arr['action_schema'] = np.asarray(ACTION_SCHEMA)
        for size in (128,64):
            if size == 64:
                arr['pov'] = np.stack([downsample(x) for x in arr['pov']])
            path = dest/f'demo-{size}.npz'
            np.savez_compressed(path, **arr, row_ids=np.asarray(chosen))
            hashes[path.name] = sha(path)
    summary = dict(source=str(folder), job=job, trace_sha=result['trace_sha'],
                   source_manifest_sha=sha(folder.parent/'manifest.json'), raw_digest=digest.hexdigest(),
                   selection='legal_unreviewed' if approved is None else 'reviewed',
                   row_ids=chosen, files=hashes, rows=len(chosen), compact_waits=compact_waits,
                   removed_waits=len(selected)-len(keep), action_count=len(names),
                   vector_size=vector_size() if compact_waits else dim,
                   action_schema='legacy33' if legacy else ACTION_SCHEMA,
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
    p.add_argument('--compact-waits', action='store_true', help='Keep at most 12 samples per stable wait, including both ends')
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
        s = export(f, args.out/f.name, None if review is None else review[f.name], compact_waits=args.compact_waits)
        reports.append(s)
        print(f.name, s['rows'], s['quality'], s['evidence'])
    save(args.out/'summary.json', reports)


if __name__ == '__main__':
    main()
