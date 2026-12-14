"""Offline reproduction. Archived positions, actions and visible entities.
The grid was not logged. Supply a synthetic slope instead of inferring hidden blocks.
Every decision is evaluated on the historical state, not a new rollout.
"""
import importlib.util, sys, json, math
from pathlib import Path
from collections import Counter
import numpy as np
from mc_rl.features import EpisodeMemory
from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, grid_index
from mc_rl.tasks import TaskTracker, get_task
root=Path(__file__).resolve().parent
source=root.parent/'day-nav-13/run'
rs=[json.loads(line) for line in next(source.glob('0*/trace.jsonl')).open()]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod
def sample(folder):
    load("mc_rl.teacher_navigation",folder/"teacher_navigation.py")
    mod=load("mc_rl.expert",folder/"expert.py")
    teacher=mod.Expert()
    task=get_task("survive_day")
    teacher.reset(task)
    m=EpisodeMemory()
    t=TaskTracker(task)
    t.start(rs[304]["before"],m)
    grid=np.ones(GRID_CELLS,dtype=np.int8)
    for x in range(-10,11):
        for z in range(-10,11):
            depth=min(max(x,z,0),2)
            grid[grid_index(x,-depth-1,z)]=BLOCK_CODES["dirt"]
    result={}
    for r in rs[304:311]:
        s=r["before"].copy()
        m.ticks=tick=int(s["ticks"]);m.last_macro=rs[r["row"]-1]["executed"]
        priv=dict(grid=grid,entities=r["audit"]["sight"]["entities"],ray=r["audit"]["ray"])
        proposal=teacher.act(s,priv,m,t)
        result[tick]=(proposal,teacher.day_stage,teacher.day_reason)
        print(tick,*result[tick],teacher.nav.note.get("kind"),teacher.nav.note.get("replan"))
    return result
print("Old teacher / synthetic slope on recorded states")
prior=sample(source/'source')
print("Current teacher / same inputs")
now=sample(root/'source/mc_rl')
print("Recorded actual sequence",[(int(r['before']['ticks']),r['executed'])for r in rs[304:311]])
assert prior[4024][0]=="look_level" and prior[4040][1]=="coal"
assert now[4008][0]=="attack" and now[4024][0]!="look_level"
assert all(t[1]=="food" for t in now.values())
assert now[4040][0]=="look_down"
locked=rs[758:1118]
assert all(r["executed"].startswith("turn_") and not r['audit']['water_escape'] for r in locked)
print('Island',len(locked),Counter(r['audit']['navigation'].get("replan") for r in locked))
print('First bank', next((r["before"]["ticks"],r["audit"]["bank"]) for r in rs[1118:] if r["audit"]["bank"]))
