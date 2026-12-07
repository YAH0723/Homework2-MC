import collections
import json
from pathlib import Path
old=Path("runs/p2-1796552777103/teacher-val/eat-1241/trace.jsonl")
rows=[json.loads(line) for line in old.read_text().splitlines()]
for x in rows[30:51]:
    print(x["decision"],x["selected"],x["before"]["pitch"],x["ray"],
          *(x["after"][k] for k in ("log","planks","stick","crafting_table","wooden_pickaxe","wooden_sword")),
          {k:v for step in x["emitted"] for k,v in step["keys"].items()})

