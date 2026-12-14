"""Exercise the filtered camera and actual macro angles over 1x1 cells."""
from test_teacher_day_safety import DaySafety
import collections
from mc_rl.macros import expand
hist=collections.Counter()
fails=[]
for yaw in range(0,90,15):
    for frac in (.31,.42,.5,.58,.69):
        for fz in (.31,.5,.69):
            t=DaySafety()
            t.setUp()
            t.shaft(3,frac,fz)
            t.s.update(yaw=yaw)
            actions=[]
            for i in range(28):
                move=t.act()
                actions.append(move)
                if move=="seal_above":
                    t.s['sealed']=t.m.sealed=1
                    t.put(0,2,0,"dirt")
                if t.e.day_stage=="wait" or t.e.bad_shaft:break
            hist[(t.e.day_stage, t.e.nav.note.get("unsafe_shaft"))]+=1
            if t.e.day_stage!="wait":
                fails.append((yaw,frac,fz,actions,t.e.nav.note))
print("Enclosed, successful block placement supplied by test:",hist)
print("Examples:",fails[:1])
assert not fails

