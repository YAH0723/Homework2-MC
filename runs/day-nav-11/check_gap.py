"""Run only the affected branch on archived sensor fields, not a simulated full game."""
from pathlib import Path
from types import SimpleNamespace
from mc_rl.expert import Expert
from mc_rl.tasks import get_task
from mc_rl.teacher_navigation import delta
import json,math
root=Path(__file__).resolve().parent.parent
rs=[json.loads(l) for l in next((root/"day-nav-10").glob('run/0*/trace.jsonl')).open() if l.endswith('\n')]
e=Expert()
e.reset(get_task("survive_day"))
e.mem=SimpleNamespace(last_macro=None)
for r in rs[276:280]:
    s=r['before'];a=r['audit'];n=a['navigation']; e.nav.now=s['ticks']
    e.nav.note={}
    pt=n["tree"]
    p=dict(logs=[delta(s,pt)],ray=a['ray'],log_aim={tuple(map(math.floor,pt)):n['aim_angles']})
    action=e._day_block(s,p,'log',None)
    print(int(s['ticks']),r["executed"],"->",action,e.nav.note.get("replan"))
    assert action==("mine_hold" if r["row"]==279 else r["executed"])
    e.mem.last_macro=action