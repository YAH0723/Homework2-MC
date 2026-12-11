"""Verify the completed natural-spawn demonstration and summarize its timeline."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.export_route3 import downsample
from survive_day.constants import DAY_COMPLETION_STEPS

root = Path(__file__).resolve().parent
records = []
for p in sorted(root.glob('attempt-*/*/result.json')):
    meta = json.loads(p.read_text())
    folder = p.parent
    rows = [json.loads(line) for line in (folder/'trace.jsonl').read_text().splitlines()]
    assert len(rows) == meta['rows']
    assert rows[0]['before']['ticks'] == 0
    assert all(rows[i-1]['after'] == r['before'] for i, r in enumerate(rows) if i)
    assert sum(r['after']['ticks']-r['before']['ticks'] for r in rows) == meta['episode']['survival_steps']
    pair = folder.parent/'paired'/folder.name
    with np.load(pair/'demo-128.npz') as native, np.load(pair/'demo-64.npz') as smaller:
        n = len(native['labels'])
        assert native['pov'].shape == (n,128,128,3)
        assert smaller['pov'].shape == (n,64,64,3)
        for key in ('row_ids','vec','mask','labels','groups'):
            np.testing.assert_array_equal(native[key],smaller[key])
        labels = native['labels']
        assert np.all((labels >= 0) & (labels < 33))
        assert native['mask'][np.arange(n),labels].all()
        for big,small in zip(native['pov'],smaller['pov']):
            np.testing.assert_array_equal(small,downsample(big))
        assert n == sum(r['legal'] and r['executed']!='noop' for r in rows)
    before, after = rows[0]['before'], rows[-1]['after']
    gains = {}
    for key in ('log','planks','stick','crafting_table','wooden_sword','wooden_pickaxe','meat','sealed'):
        gains[key] = [
            dict(ticks=r['after']['ticks'], step=r['row']+1,
                 before=r['before'][key], after=r['after'][key], action=r['executed'])
            for r in rows if r['after'][key]>r['before'][key]
        ]
    events = {key: r['after']['ticks'] for r in rows for key in r['milestones']}
    counts = Counter(r['executed'] for r in rows)
    ticks = Counter()
    for r in rows:
        ticks[r['executed']] += r['after']['ticks']-r['before']['ticks']
    record = dict(
        seed=meta['job']['seed'], source=folder.relative_to(root).as_posix(),
        completed=meta['stop']=='environment' and after['alive']>.5
            and not meta['episode']['died'] and after['ticks']>=DAY_COMPLETION_STEPS,
        decisions=len(rows), paired_rows=n, game_ticks=after['ticks'],
        end_alive=after['alive'], final_life=after['life'], final_food=after['food'],
        start_xyz=[before[k] for k in 'xyz'], elapsed_s=meta['elapsed_s'],
        reset_s=meta['reset_s'], milestones=events, gains=gains,
        actions=counts, action_ticks=ticks, eat_actions=counts.get('eat',0),
    )
    records.append(record)
    print({k:record[k] for k in ('seed','completed','decisions','paired_rows','game_ticks',
                                'final_life','final_food','milestones','eat_actions','elapsed_s')})
assert records
(root/'DAY_SUMMARY.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')

