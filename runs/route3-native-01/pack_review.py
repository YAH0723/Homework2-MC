"""Package the explicitly reviewed training subset with row-level provenance."""
from pathlib import Path
from collections import Counter
import json
import hashlib
import numpy as np
from mc_rl.macros import MACROS
from mc_rl.imitation import load_demos
from scripts.export_route3 import downsample

root = Path(__file__).resolve().parent
out = root/'candidate'
out.mkdir()
parts = sorted(p.parent for sub in ('reviewed-v2','reviewed-pickup')
               for p in (root/sub).glob('*/index.json'))
index = []
for p in parts:
    meta = json.loads((p/'index.json').read_text())
    assert meta['job']['split']=='train' and meta['selection']=='reviewed'
    for i in meta['row_ids']:
        index.append(dict(source=meta['source'],row=i,task=meta['job']['task'],
                          seed=meta['job']['seed'],trace_sha=meta['trace_sha']))
a,b = [load_demos([p/f'demo-{n}.npz' for p in parts],action_count=33) for n in (128,64)]
assert len(a['labels'])==len(index)
for k in ('vec','mask','labels','groups'):
    np.testing.assert_array_equal(a[k],b[k])
for x,y in zip(a['pov'],b['pov']):
    np.testing.assert_array_equal(downsample(x),y)
keep=[]
seen=set()
for i,r in enumerate(index):
    key=hashlib.sha256(b''.join(a[k][i].tobytes() for k in ('pov','vec','mask','labels'))).digest()
    if key not in seen:
        seen.add(key)
        keep.append(i)
    assert r['seed']==a['groups'][i]
    r['action']=MACROS[a['labels'][i]]
for n,data in ((128,a),(64,b)):
    np.savez_compressed(out/f'demo-{n}.npz',**{k:v[keep] for k,v in data.items()})
(out/'rows.jsonl').write_text(''.join(json.dumps(index[i])+'\n' for i in keep))
stats=dict(before=len(index),unique=len(keep),actions={m:sum(index[i]['action']==m for i in keep)
            for m in MACROS[:33]},seeds=Counter(index[i]['seed'] for i in keep))
(out/'counts.json').write_text(json.dumps(stats,indent=2))
print(stats)

