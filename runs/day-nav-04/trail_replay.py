"""Play stored position and sky histories through the route-memory detector only."""
from pathlib import Path
from mc_rl.teacher_navigation import Navigator
from mc_rl.privileged import GRID_CELLS
import json
import numpy as np

root = Path(__file__).resolve().parent
for name in ("day-nav-03",root.name):
    rows = [json.loads(line) for line in next((root.parent/name/"run").glob("0*/trace.jsonl")).open()
            if line.endswith("\n")]
    nav = Navigator()
    flags=[]
    # An empty placeholder supplies zero map knowledge. Only history is inspected here.
    empty=dict(grid=np.zeros(GRID_CELLS, dtype=np.int8))
    for r in rows:
        b=r["before"]
        if b["ticks"]>=10500:break
        last=nav.relocate_until
        nav.observe(b,empty,rows[r["row"]-1]["executed"] if r["row"] else None)
        if nav.relocate_until!=last:
            flags.append((r["row"],nav.relocate))
    print(name,'flags',len(flags),flags[:10])
