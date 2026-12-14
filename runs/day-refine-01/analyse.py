"""Audit only this development trajectory and its compact export."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from mc_rl.macros import MACRO_INDEX
from scripts.collect_route3 import sha

d=Path(__file__).resolve().parent
folder,=(d/'run').glob("000*")
r=[json.loads(s) for s in (folder/'trace.jsonl').read_text().splitlines()]
result=json.loads((folder/'result.json').read_text())
cdir=d/'compact'/folder.name
idx=json.loads((cdir/'index.json').read_text())
selected=set(idx['row_ids'])
assert len(r)==result['rows'] and sha(folder/'trace.jsonl')==result['trace_sha']
for i,x in enumerate(r):
    if x['legal'] and x['executed']!='noop' and i not in selected:
        assert x['executed']=='sneak' and not x['milestones']
with np.load(cdir/'demo-64.npz') as small, np.load(d/'run'/'paired'/folder.name/'demo-64.npz') as large:
    ids={j:i for i,j in enumerate(large['row_ids'])}
    take=[ids[j] for j in small['row_ids']]
    for k in ['labels','groups','mask','vec','pov']:
        np.testing.assert_array_equal(small[k],large[k][take])
    assert small['labels'][np.where(small['row_ids']==77)[0][0]]==MACRO_INDEX['equip_air']
    np.testing.assert_allclose(large['vec'][ids[68],-4:],[1,1.4/32,0,1],atol=1e-6)
    assert large['vec'][ids[67],-4]==0
print("elapsed",result['elapsed_s'],"reset", result['reset_s'], "stop",result['stop'])
ep=result['episode']
print("result",ep['survival_steps'],ep['life'],ep['food'],ep['died'],ep['milestones'])
print("inventory collected",ep['collected'])
print("rows",len(r),"selected",len(selected),"rejected",sum(not x['legal'] or x['executed']=='noop' for x in r),"removed_waits",idx['removed_waits'])
print("sneak",result['actions'].get('sneak'),"kept",idx['actions'].get('sneak'))
print("stage counts",Counter(x['audit']['day_stage'] for x in r))
print("hand at confirmed soft block chops",Counter(x['before']['hand'] for x in r if x['executed']=='chop' and (x['audit']['ray'] or {}).get('type') in ('dirt','leaves','log','crafting_table','sand')))
print("most common horizontal positions in food stage, rounded to 0.1", Counter(
    (round(x['after']['x'],1), round(x['after']['z'],1)) for x in r if x['audit']['day_stage']=='food').most_common(2))
print("equipment changes",[(i,x['executed'],x['before']['hand'],x['after']['hand']) for i,x in enumerate(r) if x['executed'].startswith('equip_')])
print("compact data exactly matched original selected rows. Before/after placement labels aligned.")
