"""Trajectory checks. No target is inferred from the full-grid log count."""
from pathlib import Path
from itertools import groupby
import math
import json
from mc_rl.privileged import ANIMALS
from mc_rl.teacher_sight import LIMIT, SLOPE, EYE, camera
import numpy as np

root=Path(__file__).resolve().parent

def read(folder):
    p=next((root.parent/folder/'run').glob('0*/trace.jsonl'))
    return [json.loads(line) for line in p.open() if line.endswith('\n')]

def goals(rows):
    out=[]
    for r in rows:
        nav=r["audit"]["navigation"]
        if nav.get("kind")!="animal" or not nav.get("goal"):
            continue
        b=r["before"]
        x,y,z=[v-b[k] for v,k in zip(nav["goal"],"xyz")]
        out.append((r["row"],round(math.hypot(x,z),3),
                    round(abs((math.degrees(math.atan2(-x,z))-b["yaw"]+180)%360-180),2)))
    return dict(count=len(out),first=out[:1],max_horizontal=max((q[1] for q in out),default=None),
                beyond_seven=sum(q[1]>7 for q in out), yaw_beyond_40=sum(q[2]>40 for q in out))

def audit(rows):
    seen=[]
    checks=0
    max_angle=0.
    max_range=0.
    matched=[]
    looked=[]
    hit=[]
    for r in rows:
        q=r['audit']; n=q['navigation']; b=r['before']
        sight=q['sight']
        animals=[e for e in sight['entities'] if e['name'] in ANIMALS]
        if animals:
            seen.append((r["row"],int(b["ticks"]),animals[0]["name"]))
        for e in sight['entities']:
            h=.2 if e["name"] not in ANIMALS else (.35 if e["name"] in ("Rabbit","Chicken") else .78)
            v=np.array([e["dx"],e["dy"]+h-EYE,e["dz"]])
            assert np.linalg.norm(v) <= LIMIT + 1e-6
            u,t,w=camera(b)@v
            assert w>0 and max(abs(u),abs(t))<=(SLOPE+1e-7)*w
            checks+=1
            max_angle=max(max_angle,math.degrees(math.atan2(max(abs(u),abs(t)),w)))
            max_range=max(max_range,float(np.linalg.norm(v)))
        if n.get("kind")=="animal" and n.get("goal"):
            assert any(all(abs(a-b[k]-e['d'+k])<1e-4 for a,k in zip(n['goal'],'xyz')) for e in animals),r['row']
            matched.append(r['row'])
        if n.get('kind')=='last_seen':
            j=r['row']
            assert 0<n['age']<=48
            prior=next(old for old in reversed(rows[:j]) if old["before"]["ticks"]==b['ticks']-n['age'])
            assert prior['audit']['navigation'].get('goal')==n['goal']
            looked.append(j)
        if r["executed"]=="attack":
            assert (q["ray"] or {}).get("type") in ANIMALS
            hit.append(r["row"])
    def number(action):
        return sum(r['executed']==action for r in rows)
    def opening(column):
        return [(r["row"],int(r["after"]["ticks"]),int(r["after"][column])) for r in rows if r["after"][column]>r["before"][column]]
    def window(flags):
        winning=max((list(seq) for key,seq in groupby(rows,lambda r:r['executed'] in flags) if key),key=len,default=[])
        return [len(winning),[r['row'] for r in winning[::max(1,len(winning)-1)]]]
    day=[r for r in rows if r['before']['ticks']<10500]
    return dict(rows=len(rows),ticks=rows[-1]['after']['ticks'],
        current_targets=goals(rows), prior_targets=goals(read('day-nav-03')),
        visible_entity_checks=checks,first_seen=seen[:1],visible_animal_steps=len(seen),
        matched_animal_steps=len(matched),first_attack=hit[:1],attacks=len(hit),memory_checks=len(looked),
        max_camera_angle=max_angle, max_eye_range=max_range,
        no_visible_entities_despite_sensor=sum(bool(r["audit"]["sensor_entities"]) and not r["audit"]["sight"]["entities"] for r in day),
        camera_streak=window({'look_up','look_down','look_level'}),
        scan=sum(r['audit']['navigation'].get('replan')=='scan_horizon' for r in day),
        trail=sum(r['audit']['navigation'].get('kind')=='return_trail' for r in day),
        wait_before_seal=sum(not r['before']['sealed'] and r['executed']=='sneak' for r in rows),
        pickups={k:opening(k) for k in ('log','planks','meat','coal','torch','wooden_pickaxe','wooden_sword','sealed')},
        end={k:rows[-1]['after'][k] for k in ('log','food','life','meat','torch','sealed','light')})
if __name__=='__main__':
    out=audit(read(root.name))
    print(json.dumps(out,ensure_ascii=False))
    if next((root/'run').glob('0*/result.json'),None):
        (root/'sight_summary.json').write_text(json.dumps(out,indent=2)+'\n')
