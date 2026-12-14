import json,itertools,collections,math
from pathlib import Path
for path in ("day-nav-15-full","day-nav-15"):
 data=[json.loads(l) for l in Path(f"runs/{path}/run/000-survive_day-86243/trace.jsonl").read_text().splitlines()]
 print(path)
 for t1,t2 in [(4624,7000),(5000,7000)]:
  g=[r for r in data if t1<=r["before"]["ticks"]<t2]
  print(t1,t2,"n=",len(g),"turn=",sum(r["executed"].startswith("turn_") for r in g),collections.Counter(r['audit']['day_reason'] for r in g),"xz",[(min([r["before"][k] for r in g]),max([r["before"][k] for r in g])) for k in 'xz'])
 for r in data:
  b=r["before"]; c=r["after"];a=r["audit"]
  if 9944<=b["ticks"]<10136 or b["ticks"] in (10440,14864,14936,15000):
   print(*[b[k] for k in ['ticks','y','pitch','life','sealed','sky','dirt']],r['executed'],c['y'],a["ray"],a['day_reason'],a['sight']['visible_cells'])
