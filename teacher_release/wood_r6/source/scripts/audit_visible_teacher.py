"""Check land walks and side detections against recorded teacher-only observations."""
import json, math, sys, hashlib
from pathlib import Path
import numpy as np

repo=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(repo))
from mc_rl.visible_tree import crosshair_tree, sight_to_point, direct_corridor, wrap, in_camera

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def save(p,value):
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

root=repo/'runs/visible-tree-v1-20261212'
batch=Path(sys.argv[1]).resolve()
manifest=read(batch/'manifest.json')
assert digest(batch/'source/visible_tree.py')==manifest['hashes']['visible_tree.py']
results=[]
for path in sorted(batch.glob('*/result.json')):
    folder=path.parent
    result=read(path)
    assert result['trace_sha']==digest(folder/'trace.jsonl')
    rows=[json.loads(s) for s in (folder/'trace.jsonl').read_text().splitlines()]
    detections=[];locks=[];headings=[];streak=longest=walk=attacks=0
    for r in rows:
        v=r['audit']['visible_tree'];a=v['audit'];event=a['event']
        state=r['before'];i=r['row']
        if event=='land_heading_selected':
            headings.append(dict(row=i,yaw=v['land_yaw'],reason=a.get('reason','initial')))
        if a['phase']=='reposition' and r['executed'] in ('forward','forward_jump'):
            assert abs(wrap(state['yaw']-r['after']['yaw']))<.01
            assert abs(wrap(state['yaw']-v['land_yaw']))<=.6
            streak+=1;walk+=1;longest=max(streak,longest)
        else:streak=0
        if event not in ('tree_in_view','visible_tree_locked','locked_visible_trunk_chop'):continue
        with np.load(folder/'teacher-input'/f'{i:06d}.npz') as raw:
            priv=dict(grid=raw['grid'],grid_offset=raw['grid_offset'],ray=json.loads(str(raw['ray_json'])))
        if event=='tree_in_view':
            p=a['point'];rel=[p[j]-state[k] for j,k in enumerate(('x','y','z'))]
            col=(math.floor(p[0]),math.floor(p[2]))
            ok,hit=sight_to_point(state,priv,p,col)
            assert ok and hit.get('code')==2 and in_camera(state,rel)
            assert math.hypot(rel[0],rel[2])<=manifest['visibility_radius']
            assert direct_corridor(state,priv,p,1.2)['clear']
            detections.append(dict(row=i,yaw_error=round(a['yaw_error'],2),column=col))
        else:
            hit=crosshair_tree(state,priv,manifest['visibility_radius'])
            assert hit and [hit['world'][0],hit['world'][2]]==v['column']
            if event=='visible_tree_locked':
                assert r['executed']=='noop' and direct_corridor(state,priv,hit['point'],1.2)['clear']
                locks.append(dict(row=i,column=v['column'],distance=round(hit['distance'],2)))
            else:
                assert r['executed']=='chop' and hit['distance']<=4.
                attacks+=1
    entry=dict(seed=result['job']['seed'],split=result['job']['split'],logs=int(rows[-1]['after']['log']),
        rows=len(rows),game_ticks=int(rows[-1]['after']['ticks']),stop=result['stop'],land_steps=walk,
        longest_straight=longest,headings=headings,detections=detections,locks=locks,attacks=attacks,
        replay=folder.name+'/replays/teacher.html')
    print(entry['seed'],entry['logs'],walk,longest,len(headings),len(detections),len(locks))
    results.append(entry)
assert len(results)==len(manifest['jobs'])
save(batch/'audit.json',results)
