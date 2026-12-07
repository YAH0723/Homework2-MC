import collections, json, math
from pathlib import Path
r=Path("runs")
files=[r/"p2-1796552777103/teacher-eat-recheck/eat-1203/trace.jsonl",
       r/"p2-1796552777103/teacher-val/eat-1241/trace.jsonl"]
for f in files:
    a=[json.loads(x) for x in f.read_text().splitlines()]
    if "1203" in str(f):
        b=[x for x in a if x["selected"]=="sprint_jump"]
        d=[math.hypot(x["after"]["x"]-x["before"]["x"],x["after"]["z"]-x["before"]["z"]) for x in b]
        print("Historical sprint:", len(b),"under .05 blocks",sum(x<.05 for x in d),"under .25",sum(x<.25 for x in d),"above 2 blocks",sum(x>2 for x in d))
        num_vertical=sum(abs(x["before"]["y"]-x["after"]["y"])>.25 for x in b)
        print("Vertical:",num_vertical,"first/last",[(x["decision"],x["before"]["x"],x["before"]["z"],x["before"]["y"],x["before"]["yaw"],x["before"]["stuck"],x["ray"]) for x in b[:2]+b[-5:]])
        print("Hunt chain:",[(x["decision"],x["selected"],x["before"]["hand"],x["ray"],x.get("events")) for x in a if x["selected"] in ("craft_sword","equip_sword","attack") or x.get("newly")])
    else:
        for n in (31,32,48,49,50,190):
            x=a[n-1]
            print(n,x["selected"],x["before"].get("pitch"),x["after"].get("pitch"),x["ray"],x["emitted"],{k:x["after"].get(k) for k in ("wooden_pickaxe","wooden_sword")})

