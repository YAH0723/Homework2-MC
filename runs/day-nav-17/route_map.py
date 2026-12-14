"""Render recorded coordinates only. No terrain is inferred from the seed."""
from pathlib import Path
import json
import math
import sys
from collections import Counter

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from mc_rl.macros import MACRO_DESCRIPTIONS

trace=root/'runs/day-nav-16/run/000-survive_day-86243/trace.jsonl'
rows=[]
for line in trace.open():
    r=json.loads(line)
    b,a=r['before'],r['after']
    nav=r['audit']['navigation']
    action=r['executed']
    rows.append([int(b['ticks']),round(b['x'],3),round(b['z'],3),round(b['y'],2),
                 round(b['yaw']%360,1),r['audit']['day_stage'],MACRO_DESCRIPTIONS.get(action,action),
                 round(math.hypot(b['x']-a['x'],b['z']-a['z']),2),
                 nav.get('coal_heading'),nav.get('coal_redirect') or nav.get('replan',''),nav.get('obstacle','')])
assert len(rows)==2666 and rows[-1][0]==23984
html=Path(__file__).with_name('route_template.html').read_text()
Path(__file__).with_name('ROUTE_16.html').write_text(html.replace('/*TRACE*/',json.dumps(rows,ensure_ascii=False,separators=(',',':'))))

