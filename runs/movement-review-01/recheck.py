"""Run at repo root with PYTHONPATH=. Frozen actions, no simulator."""
from pathlib import Path
import json, math
from collections import Counter
from mc_rl.features import EpisodeMemory, HORIZONTAL_MOVES
from mc_rl.expert import Expert
from runpy import run_path
old = run_path(str(Path(__file__).parent/'mc_rl/expert.py'))['Expert']()
new = Expert()
for teacher in (old, new):
    teacher.reset('survive_day')

for day, folder in [('table','runs/teacher-table-01/run'),('early','runs/route3-daylight-01/attempt-1')]:
    path, = Path(folder).glob("000*/trace.jsonl")
    rows = [json.loads(line) for line in path.open()]
    mem = EpisodeMemory()
    mem.observe(rows[0]['before'])
    metrics = Counter()
    print(path)
    for r in rows:
        b, a, m = r['before'], r['after'], r['executed']
        if day == 'table' and r['row'] == 86:
            print('row 86 before, _go isolated only:', [old._go(b, r['audit']), new._go(dict(b, stuck=mem.stuck), r['audit'])])
        mem.observe(a, previous=b, macro=m)
        d = math.hypot(b['x']-a['x'],b['z']-a['z'])
        move = m in HORIZONTAL_MOVES
        for key, v in (('old', a['stuck']), ('new', mem.stuck)):
            metrics[key+' >=2'] += v>=2
            metrics[key+' >=2 after nonmove'] += v>=2 and not move
            metrics[key+' >=2 before tick 9000'] += v>=2 and a['ticks'] < 9000
        metrics['attempts'] += move
        metrics['blocked'] += move and d < 0.15
        assert (mem.stuck>0) == (move and d<0.15)
        if day=='table' and r['row'] in (82,86,90):
            print('row',r['row'],m,'after old/new', a['stuck'],mem.stuck,'tables',b['crafting_table'],a['crafting_table'])
        if day=='table' and r['row']==281:
            x,_,z = r['audit']['target']
            angle = math.degrees(math.atan2(b['x']-x,z-b['z']))
            print('row 281 approx. angle before turn (rounded target)', (angle-b['yaw']+180)%360-180)
    print(len(rows),dict(metrics))
