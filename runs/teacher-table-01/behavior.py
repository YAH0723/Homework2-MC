"""Evidence from the archived development trajectories. No weight updates."""
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np
from mc_rl.features import VECTOR_NAMES
from scripts.export_route3 import annotate

here = Path(__file__).resolve().parent
prev = here.parent / 'route3-daylight-01' / 'attempt-1'
swaps = dict(turn_left='turn_right', turn_right='turn_left',
             turn_left_big='turn_right_big', turn_right_big='turn_left_big',
             look_up='look_down', look_down='look_up')

def summarize(run):
    folder = next(run.glob("000-survive_day-*"))
    rows = [json.loads(line) for line in (folder/'trace.jsonl').read_text().splitlines() if line.endswith('}')]
    def indexes(predicate):
        return [r['row'] for r in rows if predicate(r)]
    def lost(r, item):
        return r['after'][item] < r['before'][item]
    def gain(r, item):
        return r['after'][item] > r['before'][item]
    def ray(r):
        return (r['audit']['ray'] or {}).get('type','none')
    def last_position(r):
        return [r['before'][k] for k in ('x','y','z')]
    swap_rows = [i for i in range(1,len(rows))
                 if swaps.get(rows[i-1]['executed'])==rows[i]['executed']]
    pick = indexes(lambda r:gain(r,'crafting_table') and r['executed'] != 'craft_table')
    carry = indexes(lambda r:lost(r,'crafting_table') and r['executed'] == 'place_table')
    sword = indexes(lambda r:r['executed']=='chop' and r['before']['hand']=='wooden_sword')
    table_stale = indexes(lambda r:r['before']['table_near'] > .5 and r['before']['crafting_table'] and r['row']>pick[0]) if pick else []
    phase_counts = Counter(r['audit']['day_reason'] for r in rows)
    events = Counter(e for a in annotate(rows) for e in a['evidence'])
    transitions = []
    for r in rows:
        stage = r['audit']['day_stage']
        if not transitions or stage != transitions[-1][2]:
            transitions.append([r['row'],r['before']['ticks'],stage,r['audit']['day_reason']])
    meal_opps = indexes(lambda r:r['before']['food']<20 and r['before']['meat']>=2)
    # Actual legal 128-pixel training candidates. Clocks alone separate many still frames.
    image_stats = {}
    demo=run/'paired'/folder.name/'demo-128.npz'
    if demo.exists():
        groups=defaultdict(list)
        time_index = [name for name,scale in VECTOR_NAMES].index('ticks')
        with np.load(demo) as data:
            vec=data['vec']
            vec[:,time_index]=0
            for i,frame,v,m,a in zip(data['row_ids'],data['pov'],vec,data['mask'],data['labels']):
                signature=sha256(frame.tobytes()+v.tobytes()+m.tobytes()).hexdigest()
                groups[signature].append((int(i),int(a)))
        conflicts=[g for g in groups.values() if len(set(a for i,a in g))>1]
        image_stats=dict(rows=sum(map(len,groups.values())),unique_except_ticks=len(groups),
                         ambiguous_groups=len(conflicts),ambiguous_rows=sum(map(len,conflicts)),
                         examples=[[(i,rows[i]['executed']) for i,_ in g[:6]] for g in conflicts[:3]])
    return dict(rows=len(rows), spawn=last_position(rows[0]), end={k:rows[-1]['after'][k] for k in
                ('ticks','life','food','meat','sealed','torch','light','sky','crafting_table')},
                phase_counts=phase_counts,transitions=transitions,events=events,
                post_place=carry, recovered=pick, raw_near_and_carried_after_pickup=table_stale,
                chopped_with_sword=Counter(ray(rows[i]) for i in sword),sword_lost=indexes(lambda r:lost(r,'wooden_sword')),
                adjacent_opposite_turns=len(swap_rows),opposites_returning=sum(rows[i]['audit']['day_reason']=='return_to_table' for i in swap_rows),
                meal_before_shelter=sum(rows[i]['before']['ticks']<9000 for i in meal_opps),
                meal_any=len(meal_opps), hunger_min=min(r['before']['food'] for r in rows),
                sneaking=sum(r['executed']=='sneak' for r in rows),
                raw_128_except_ticks=image_stats)

if __name__ == '__main__':
    result = {tag:summarize(run) for tag,run in (('previous',prev),('workbench',here/'run'))}
    (here/'behavior.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    for tag,d in result.items():
        print(tag, d['rows'], d['end'], d['phase_counts'])
        print({k:d[k] for k in ('recovered','chopped_with_sword','adjacent_opposite_turns',
                                'opposites_returning','sneaking','meal_any','raw_128_except_ticks')})
