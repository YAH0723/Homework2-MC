"""Compare policies on archived inputs with synthetic geometry, no environment."""
import importlib.util
import json
import sys
import math
from collections import Counter
from pathlib import Path
import numpy as np

from mc_rl.features import EpisodeMemory
from mc_rl.privileged import BLOCK_CODES as B, GRID_CELLS, grid_index
from mc_rl.tasks import TaskTracker, get_task

D=Path(__file__).resolve().parent
R=[json.loads(l) for l in (D.parent/'day-nav-15-full/run/000-survive_day-86243/trace.jsonl').read_text().splitlines()]
by={int(r['before']['ticks']):r for r in R}
def load(path):
    spec=importlib.util.spec_from_file_location("expert_probe",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Expert

def make(expert, tick):
    e=expert()
    task=get_task("survive_day")
    e.reset(task)
    m=EpisodeMemory()
    m.observe(by[tick]["before"])
    tr=TaskTracker(task)
    tr.start(by[tick]["before"].copy(),m)
    return e,m,tr

def at(e,m,tr,tick,grid):
    row=by[tick]
    s=row['before'].copy()
    m.last_macro=R[row["row"]-1]["executed"]
    m.ticks=tick
    tr.prev=R[row['row']-1]['before'].copy()
    tr.state=s
    raw=dict(grid=grid,entities=row['audit']['sight']['entities'],ray=row['audit']['ray'])
    return e.act(s,raw,m,tr)

def sample(expert):
    e,m,tr=make(expert,4624)
    seen=by[4616]['audit']['navigation']
    last=tuple(seen["goal"])
    e.last_prey=(4616,"Sheep",last)
    e.prey_attacked=True
    e.encounter_count=by[4616]["before"]["mutton"]
    e.nav.coal.pause(25.)
    start=None
    history=[]
    # Supply only ordinary flat ground. Retain recorded poses even if the
    # counterfactual teacher chooses something different. Stop at release.
    flat=np.ones(GRID_CELLS,dtype=np.int8)
    for x in range(-10,11):
        for z in range(-10,11):
            flat[grid_index(x,-1,z)]=B["dirt"]
    for tick in range(4624,7000,8):
        if tick not in by:continue
        action=at(e,m,tr,tick,flat)
        if e.last_prey is None:
            start=tick
            print("Released",tick,action,e.day_stage,e.nav.note.get("hunt_lost"),e.nav.note.get("coal_heading"))
            assert not e.nav.note.get("hunt_collected")
            break
        history.append(action)
    print("Steps committed to stale hunt on old poses:",len(history),Counter(history))
    # Separate association test: already filtered animal list from the log.
    accepted=[]
    for tick in (5896,6016,6072,6080):
        s=by[tick]["before"]
        a=by[tick]["audit"]
        m.ticks=tick
        q=e._visible_prey(s,dict(entities=a["sight"]["entities"],ray=a["ray"]))
        sheep=next(x for x in a["sight"]["entities"] if x["name"]=="Sheep")
        gap=math.dist(last,[s[k]+sheep["d"+k] for k in "xyz"])
        print("Association",tick,"gap from old point",round(gap,3),"accepted",q[0] if q else "-")
        accepted.append(bool(q))
    # Independent forced landing test. At 10048 the old state is injected
    # even if the new teacher would not have issued the second dig.
    e,m,tr=make(expert,10000)
    e.shaft_anchor=tr.dig_anchor=tuple(by[9952]["before"][k] for k in "xyz")
    acts=[]
    for tick in (10000,10048,10080,10440):
        grid=flat.copy()
        if tick==10000:
            for dx,dz in ((0,-1),(0,1),(-1,0),(1,0)):
                for y in (0,1):grid[grid_index(dx,y,dz)]=B["dirt"]
        else:
            grid[grid_index(0,-1,0)]=B["stone"]
        action=at(e,m,tr,tick,grid)
        acts.append(action)
        print("Forced observation",tick,"actual",by[tick]["executed"],"proposal",action,e.day_reason,
              "rejection",e.nav.note.get("unsafe_shaft"),"committed",e.committed)
    return start,accepted,acts

print("Observation-conditioned comparison only. Original grid not archived. No new trajectory, kill, seal or survival result.")
print("V15")
a=sample(load(D/'before/mc_rl/expert.py'))
print("V16")
b=sample(load(D/'source/mc_rl/expert.py'))
assert a[0] is None and not any(a[1])
assert b[0] and b[0]<=4776 and all(b[1])
assert a[2][:2]==["dig_down","seal_above"] and a[2][-1]=="sneak"
assert b[2][0]=="sneak" and not set(b[2][1:]).intersection({"dig_down","seal_above","mine_hold"})
print("PASS")

