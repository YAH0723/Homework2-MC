import collections
import json
from pathlib import Path

r = Path("runs")
h, p = r/"p2-1796552777103", r/"p2-1-1796556569404"
files = [*sorted((p/"teacher-base").glob("*/trace.jsonl")),
         h/"teacher-val/eat-1241/trace.jsonl", *h.glob("**/eat-1203/trace.jsonl")]
for f in files:
    a = []
    for line in f.read_text().splitlines():
        try:
            a.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    if not a:
        continue
    print(f.relative_to(r), len(a), collections.Counter(x.get("executed") for x in a))
    event_rows = [(i+1, x.get("selected"), x.get("newly"), x.get("after",{}).get("meat"),
                   x.get("before",{}).get("food")) for i,x in enumerate(a)
                  if x.get("newly") or (i and x.get("after",{}).get("meat") != a[i-1].get("after",{}).get("meat"))]
    print("events",event_rows[:20],"water",collections.Counter(tuple(x.get("water_column") or []) for x in a).most_common(5))
    for i in ([0,10,30,45,47,48,49,50] if "1241" in str(f) else [0, len(a)-1]):
        if i < len(a):
            x=a[i]
            print(i+1,{k:x.get("before",{}).get(k) for k in ("x","z","yaw","food","saturation","log","planks","stick","table_near","wooden_sword","meat","air")},
                  x.get("water_column"),x.get("selected"),x.get("events"),
                  [(y.get("native_food_fields"),y.get("food"),y.get("saturation")) for y in x.get("emitted",[])][:2])
 
