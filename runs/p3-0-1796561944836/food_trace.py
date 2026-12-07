from pathlib import Path
from collections import Counter
from math import hypot
import json
base=Path(__file__).resolve().parent
files=[base/"train-a/eat-1203/trace.jsonl",base/"train-extra/eat-1203/trace.jsonl",
       base.parent/"p2-1-1796556569404/eat-followup/eat-1203/trace.jsonl"]
out={}
for f in files:
    if not f.exists():continue
    rows=[json.loads(x) for x in f.read_text().splitlines()]
    start=rows[0]["before"]
    i=next((j for j,r in enumerate(rows) if "meat1" in r["newly"]),None)
    late=rows[i+1:] if i is not None else []
    dist=lambda r:hypot(r["after"]["x"]-r["before"]["x"],r["after"]["z"]-r["before"]["z"])
    turn=[r for r in late if r["selected"].startswith("turn_")]
    groups=Counter((p.get("food"),p.get("saturation")) for r in late for x in r["emitted"]
                   for p in [x.get("native_food_fields",{})] if p)
    out[str(f.parent.relative_to(base.parent))]=dict(start=[start[k] for k in ("x","y","z")],
         post_pickup_rows=len(late), actions=Counter(r["selected"] for r in late),
         sprint_distance=round(sum(dist(r) for r in late if r["selected"]=="sprint_jump"),1),
         turn_rows=len(turn),saturation_native=[[*k,v] for k,v in groups.items()])
print(json.dumps(out,ensure_ascii=False))
(base/"food-trace-comparison.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n")

