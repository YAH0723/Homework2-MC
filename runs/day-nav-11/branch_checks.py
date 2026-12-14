"""Replay recorded inputs of specific branches. No reconstruction of unlogged terrain."""
from pathlib import Path
import json, math
from types import SimpleNamespace
from mc_rl.expert import Expert
from mc_rl.tasks import get_task
from mc_rl.teacher_navigation import delta
from mc_rl.privileged import GRID_CELLS
import numpy as np

root=Path(__file__).resolve().parent.parent
rows=[json.loads(l) for l in next((root/"day-nav-09").glob("run/0*/trace.jsonl")).open()]
for tick in (40,1144,3616,11528):
    row=next(r for r in rows if r["before"]["ticks"]==tick)
    s,a=row["before"],row["audit"]
    e=Expert()
    e.reset(get_task("survive_day"))
    e.mem=SimpleNamespace(ticks=tick,last_macro=rows[row["row"]-1]["executed"])
    # No terrain or per-ray patch stored in the old trace. Check only branches
    # that use the recorded inputs; the log aim falls back to its centre.
    p=dict(ray=a["ray"],entities=a["sight"]["entities"],grid=np.zeros(GRID_CELLS,dtype=np.int8))
    e.nav.observe(s,p,e.mem.last_macro)
    if tick in (40,1144):
        p["logs"]=[delta(s,a["navigation"]["tree"])]
        action=e._day_block(s,p,"log",None)
        assert action.startswith(("turn","look","fine")),action
    elif tick==3616:
        action=e._day_food(s,p)
        assert action=="turn_right",action
    else:
        e.water_escape=True
        e.bank=tuple(a["bank"])
        action=e._water_exit(s,p,e.mem)
        assert action=="turn_right_big" and e.water_scan and e.bank is None
    print(tick,row["executed"],"->",action,e.nav.note["replan"])