"""Diagnostic counters from immutable pre-action and post-action states. No model training."""
from collections import Counter
from itertools import groupby
from pathlib import Path
import math, json, hashlib
from mc_rl.features import HORIZONTAL_MOVES
from mc_rl.macros import MACROS, ACTION_SCHEMA
from mc_rl.privileged import ANIMALS
from survive_day.constants import DAY_COMPLETION_STEPS

HERE=Path(__file__).resolve().parent

def disp(r):
    return math.dist([r['after'][k] for k in 'xz'],[r['before'][k] for k in 'xz'])

def angle(r):
    return (r['after']['yaw']-r['before']['yaw']+180)%360-180

def turn(r):
    return r['executed'].startswith('turn_')

def arc(r):
    return r['executed'].startswith('walk_turn_')

def runs(rows,fn):
    return [list(g) for k,g in groupby(rows,key=fn) if k]

def longest(rows,fn):
    m=max(runs(rows,fn),key=len,default=[])
    return [len(m), m[0]['row'] if m else None, m[-1]['row'] if m else None]

def describe(rows, seed, result=None):
    final=rows[-1]['after']
    before=[]
    for r in rows:
        if r['after']['sealed'] or r['before']['ticks'] >= 10800:
            break
        before.append(r)
    turns=[r for r in before if turn(r)]
    pairs=[(a,b) for a,b in zip(before,before[1:]) if turn(a) and turn(b)]
    flips=[(a,b) for a,b in pairs if angle(a)*angle(b)<0]
    cancels=[(a,b) for a,b in flips if abs(angle(a)+angle(b))<1 and disp(a)+disp(b)<.2]
    walking=[r for r in before if r['executed'] in HORIZONTAL_MOVES]
    curves=[r for r in before if arc(r)]
    changed=[r for r in curves if disp(r)>=.15 and abs(angle(r))>=25]
    # Include arcs that reverse direction even while moving.
    weave=[a for a,b in zip(before,before[1:]) if arc(a) and arc(b) and angle(a)*angle(b)<0]
    yaw=sum(abs(angle(r)) for r in turns+curves)
    steps=len(before)
    d=sum(disp(r) for r in walking)
    first=lambda test:next((r['row'] for r in rows if test(r)),None)
    stopped=longest(before,turn)
    def ny(r):return r['audit']['navigation']
    for r in rows:
        if arc(r) and not r['done']:
            assert abs(angle(r) - (30 if r['executed'].endswith('right') else -30))<.1,(r["row"],angle(r))
            assert r['after']['ticks']-r['before']['ticks']==8
        if ny(r).get('kind')=='animal' and ny(r).get('goal'):
            assert any(e['name'] in ANIMALS and all(abs(v-r['before'][k]-e['d'+k])<1e-4 for v,k in zip(ny(r)['goal'],'xyz')) for e in r['audit']['sight']['entities']),r['row']
    event={k:sum(max(r['after'][k]-r['before'][k],0) for r in rows)
                 for k in ('log','meat','planks','torch','wooden_sword','wooden_pickaxe','coal')}
    return dict(seed=seed,spawn=[rows[0]['before'][k] for k in 'xyz'],steps=len(rows),before=steps,
      turns=len(turns),share=round(100*len(turns)/max(1,steps),1),still=sum(disp(r)<.1 for r in turns),
      pairs=len(pairs),flips=len(flips),cancels=len(cancels),longest=stopped,
      same3=sum(len(g)==3 for g in runs(before,turn)),long_walk=longest(before,lambda r:r['executed'] in HORIZONTAL_MOVES and disp(r)>=.15),
      first_cancel=cancels[0][0]['row'] if cancels else None,first_curve=changed[0]['row'] if changed else None,
      first_detour=first(lambda r:ny(r).get('source')=='seen_path'),
      moves=len(walking),blocked=sum(disp(r)<.15 for r in walking),arc=len(curves),arc_ok=len(changed),
      weave=len(weave),degrees=round(yaw),path_len=round(d,1),degrees_per_block=round(yaw/max(1,d),2),
      sidesteps=sum('left' in r['executed'] or 'right' in r['executed'] for r in walking if not arc(r)),
      unique=len({(math.floor(r['before']['x']),math.floor(r['before']['z'])) for r in before}),
      turn_reason=Counter(ny(r).get('replan') or ny(r).get('kind') or r['audit']['day_reason'] for r in turns),
      stage=Counter(r['audit']['day_reason'] for r in before),
      ate=sum(r['executed']=='eat' and r['after']['food']>r['before']['food'] and r['after']['meat']<r['before']['meat'] for r in rows),
      gained=event,final={k:final[k] for k in ('life','food','log','meat','torch','light','sealed','alive','ticks')},
      first_seal=next((r['after']['ticks'] for r in rows if r['after']['sealed']),None),
      live=bool(final['alive'] and final['ticks']>=DAY_COMPLETION_STEPS),illegal=sum(not r['legal'] for r in rows),
      stop=result['stop'] if result else None,seconds=round(result['elapsed_s'],2) if result else None)

def run(folder):
    manifest=json.loads((folder/'manifest.json').read_text())
    if folder.parent==HERE:
        assert manifest['macros']==list(MACROS) and manifest['action_schema']==ACTION_SCHEMA
    for name,check in manifest['hashes'].items():
        assert hashlib.sha256((folder/'source'/name).read_bytes()).hexdigest()==check
    for f in sorted(folder.glob('0*/result.json')):
        res=json.loads(f.read_text())
        trace=f.parent/'trace.jsonl'
        assert hashlib.sha256(trace.read_bytes()).hexdigest()==res['trace_sha']
        rows=[json.loads(line) for line in trace.open()]
        assert len(rows)==res['rows']
        yield describe(rows,res['job']['seed'],res)

if __name__=='__main__':
    all_days=[*run(HERE.parent/'day-nav-05/run'),*run(HERE/'run')]
    for day in all_days:
        print(day['seed'], day['share'],day['longest'],day['arc_ok'],day['cancels'],day['final'])
    (HERE/'comparison.json').write_text(json.dumps(all_days,ensure_ascii=False,indent=2)+'\n')
