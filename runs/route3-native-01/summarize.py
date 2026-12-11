"""Summarize completed teacher runs, excluding re-exports from the interaction count."""
import csv
import json
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent
table = []
for batch in ('before','after','pilot','follow','pickup'):
    for result in sorted((root/batch).glob('*/result.json')):
        folder = result.parent
        meta = json.loads(result.read_text())
        job = meta['job']
        rows = [json.loads(x) for x in (folder/'trace.jsonl').read_text().splitlines()]
        ep = meta['episode']
        paired = json.loads((root/batch/'paired'/folder.name/'index.json').read_text())
        assert len(rows)==meta['rows']
        table.append(dict(batch=batch,task=job['task'],seed=job['seed'],split=job['split'],
            xyz=tuple(rows[0]['before'][k] for k in 'xyz'),steps=len(rows),legal=paired['rows'],
            ticks=ep['survival_steps'],reset_s=round(meta['reset_s'],2),elapsed_s=round(meta['elapsed_s'],2),
            first_log=next((r['row']+1 for r in rows if r['after']['log']>0),None),
            first_table=next((r['row']+1 for r in rows if r['after']['crafting_table']>0),None),
            log_gains=sum(max(0,r['after']['log']-r['before']['log']) for r in rows),
            pickup_actions=sum(bool(r['audit'].get('pickup_active')) for r in rows),
            milestones=ep['milestones'],stop=meta['stop'],replay=str((folder/'replays/teacher.html').relative_to(root))))
with (root/'episodes.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=table[0])
    w.writeheader()
    w.writerows(table)
stats={k:sum(r[k] for r in table) for k in ('steps','legal','ticks','elapsed_s','reset_s')}
stats['episodes']=len(table)
stats['rate_with_resets']=stats['steps']/stats['elapsed_s']
stats['rate_without_resets']=stats['steps']/(stats['elapsed_s']-stats['reset_s'])
stats['steps_by_split']={s:sum(r['steps'] for r in table if r['split']==s) for s in ('train','dev')}
(root/'totals.json').write_text(json.dumps(stats,indent=2))
print(stats)

