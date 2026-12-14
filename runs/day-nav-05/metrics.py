"""Compare actual runs on one development seed. Additional notes do not alter labels."""
from pathlib import Path
from collections import Counter
from itertools import groupby
from sight_audit import read,goals
import json,math

root = Path(__file__).resolve().parent
def report(name):
    rows=read(name)
    before=rows[0]["before"]
    after=rows[-1]["after"]
    day=[r for r in rows if r["before"]["ticks"]<10500 and not r["before"]["sealed"]]
    meta=json.load(next((root.parent/name/"run").glob("0*/result.json")).open())
    start=next((r["row"] for r in rows if r["executed"]=="craft_planks"),None)
    moves=[r for r in day if r["audit"]["navigation"].get("source")=="surface_memory"]
    good=[]
    for r in moves:
        i=r["row"];entry=r["audit"]["navigation"]["entry"]
        prior=next(v for v in rows[:i] if v["before"]["ticks"]==r["before"]["ticks"]-r["audit"]["navigation"]["age"])
        b=prior["before"]
        assert b["sky"] and abs(b["y"]-entry[1]) < .061 and b["x"]==entry[0] and b["z"]==entry[2]
        if any(q["after"]["sky"] and q["after"]["y"]>=entry[1]-.5 for q in rows[i:i+20]):
            good.append(i)
    # Longest interval dwelling within a small area, including stationary actions.
    # Can include valid work; it is not a count of invalid actions.
    best=(0,)
    for i,r in enumerate(day):
        x0=x1=r["before"]["x"]
        z0=z1=r["before"]["z"]
        for j in range(i,len(day)):
            a=day[j]["after"]
            x0,x1=min(x0,a["x"]),max(x1,a["x"])
            z0,z1=min(z0,a["z"]),max(z1,a["z"])
            if x1-x0>12 or z1-z0>12:
                break
            if j-i+1>best[0]:
                best=(j-i+1,i,day[j]["row"])
    ratio=[]
    for k,g in groupby(day,key=lambda r: r['executed'] in ('look_down','look_up','look_level')):
        if k: ratio.append(len(list(g)))
    first=goals(rows)
    return dict(name=name, spawn=[before[k] for k in "xyz"], day_cells=len({(math.floor(r["before"]["x"]),math.floor(r["before"]["z"])) for r in day}),
            gather=meta["episode"]["collected"],early_logs=rows[start]["before"]["log"] if start is not None else None,
            wood_left=after["log"],elapsed_s=meta["elapsed_s"],ticks=after["ticks"],food=after["food"],life=after["life"],
            sealed=after["sealed"],light=after["light"],steps=len(rows),goals=first,
            pitch=max(ratio,default=0),window=best,entrance_checks=len(moves),later_sky=len(good),
            first_entry=([moves[0]['row'],moves[0]['audit']['navigation']['entry']] if moves else None),
            new_cells=Counter(r["audit"]["navigation"].get("replan") for r in day),
            first_good=good[:1],events=meta["episode"]["events"],milestones=meta["episode"]["milestones"],
            light_placement=[(r['row'],r['after']['ticks'],r['before']['light'],r['after']['light']) for r in rows if r['executed']=='place_torch'])
if __name__=="__main__":
    all_runs=[report("day-nav-"+s) for s in ("03","04","05") if next((root.parent/("day-nav-"+s)/"run").glob("0*/result.json"),None)]
    for v in all_runs:
        print(v['name'],v['window'],v['day_cells'],v['pitch'],v['entrance_checks'],v['later_sky'])
    if len(all_runs)==3:
        (root/'metrics.json').write_text(json.dumps(all_runs,indent=2)+'\n')
