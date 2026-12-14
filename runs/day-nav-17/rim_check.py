"""Replay two recorded poses against a controlled two-block hole, not the missing world grid."""
import json,math
from pathlib import Path
import numpy as np
from mc_rl.expert import Expert
from mc_rl.tasks import get_task
from mc_rl.features import EpisodeMemory
from mc_rl.privileged import GRID_CELLS, grid_index, BLOCK_CODES as B
from mc_rl.macros import expand
F=Path('runs/day-nav-16/run/000-survive_day-86243/trace.jsonl')
rows={int(r["before"]["ticks"]):r for r in map(json.loads,F.open())}
for start in (10144,11008):
    g=np.ones(GRID_CELLS,dtype=np.int8)
    for x in range(-10,11):
        for z in range(-10,11):
            for y in (-3,-2,-1):
                if x or z or y==-3:g[grid_index(x,y,z)]=B["dirt"]
    e=Expert();e.reset(get_task("survive_day"))
    s=rows[start]['before'].copy()
    print('at',start,'x y z',[round(s[k],2) for k in 'xyz'])
    e.bad_shaft=s["x"],s["z"]
    m=EpisodeMemory();m.observe(s);e.mem=m;last="sneak"
    for i in range(35):
        p=e.sight.observe(s,dict(grid=g,entities=[]))
        e.nav.observe(s,p,last)
        a=e._relocate_shaft(s,p)
        t=e.nav.terrain
        if i in (0,1,6,12,30) or not a.startswith("turn_"):
            print(int(s['ticks']),t.start,round(s['yaw']%360),a,e.nav.note.get('replan'),e.nav.note.get('obstacle'))
        if not a.startswith(("turn_","look_")):break
        for step in expand(a,s,8):
            dp,dy=step.get("camera",(0.,0.))
            s["pitch"]=max(-90.,min(90.,s["pitch"]+dp*8))
            s["yaw"]+=dy*8
        s['ticks']+=8
        last=a
