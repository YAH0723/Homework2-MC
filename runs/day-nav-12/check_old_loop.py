"""Exercise only the coal search detector on real recorded positions, without changing any actions."""
import json
from pathlib import Path
from mc_rl.teacher_navigation import CoalSearch
root=Path(__file__).resolve().parent
rows=[json.loads(l) for l in next((root.parent/"day-nav-11/run").glob('0*/trace.jsonl')).open()]
for start,end in [(4024,9944),(7264,7904)]:
    detector=CoalSearch()
    events=[]
    for r in rows:
        b=r['before']
        if start<=b['ticks']<end and r['audit']['day_reason']=='scout_surface':
            why=detector.update(b)
            if why:
                events.append((int(b["ticks"]),why,round(detector.heading,1)))
    print(start,end,events)
    assert any(7264<=tick<=7904 and why=="coal_loop" for tick,why,_ in events)