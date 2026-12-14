"""Controlled near-wall test, NOT a Minecraft replay. Run from project root
with PYTHONPATH=tests:. MC_RL_WALK_TURNS=1 python runs/day-nav-15/wall.py
"""
import json,math
from pathlib import Path
from test_teacher_shore import ShoreTests
from mc_rl.macros import expand
path=Path("runs/day-nav-13/run/000-survive_day-86243/trace.jsonl")
rows=[json.loads(line) for line in path.open()]
jump,scan=[r for r in rows if r["before"]["ticks"] in (6384,6392)]
for r in (jump,scan):
    print("Recorded",r["before"]["ticks"],r["executed"],r["audit"]["ray"],
          [r["before"][k] for k in ("x","y","z","yaw","pitch","stuck")],
          r["audit"]["bank"],r["audit"]["navigation"])
print("Assumptions: water at feet, two solid layers, free above. Synthetic changes after first decision.")
for material,delay in (("dirt",3),("stone",6)):
    t=ShoreTests()
    t.setUp()
    t.s.update({k:scan["before"][k] for k in ("x","y","z","pitch","yaw","air","stuck")})
    t.m.ticks=6384
    t.m.last_macro=jump["executed"]
    t.e.water_escape=True
    t.e.water_stalls=1
    t.e.bank=tuple(jump["audit"]["bank"])
    t.put(0,0,0,"water")
    t.put(0,0,-1,"dirt")
    t.put(0,1,-1,material)
    mined=0
    print("Modelled wall",material,"external removal after",delay,"mining decisions")
    for i in range(32):
        s=t.s
        pitch=s["pitch"]
        a,b=map(math.radians,(s["yaw"],pitch))
        d=(s["z"]-364.)/max(.001,-math.cos(a)*math.cos(b))
        h=math.floor(s["y"]+1.62-d*math.sin(b))
        t.ray=None
        if h==64 or (h==65 and mined<delay):
            t.ray=dict(hit="block",type="dirt" if h==64 else material,distance=d)
        if i==0 and material=="dirt":
            t.ray=scan["audit"]["ray"]
        move=t.act()
        n=t.e.nav.note
        print(s["ticks"],round(s["y"],2),pitch,h,move,n.get("replan"),n.get("bank_block"))
        s.update(stuck=0,y=64.625 if i==0 else 64.)
        if move=="equip_pickaxe":
            s["hand"]="wooden_pickaxe"
        if move=="mine_hold":
            assert h==65 and n["bank_block"]==(-158,65,363)
            assert expand(move,s,8)==[{"attack":1}]
            mined+=1
            if mined==delay:
                t.put(0,1,-1,"air")
        if move=="forward_jump":
            break
    assert mined==delay and move=="forward_jump" and n["replan"]=="climb_step"
    assert expand(move,s,8)==[{"forward":1,"jump":1}]
    print("PASS. Climb command only. No real landing simulated.")
