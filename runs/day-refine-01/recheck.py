"""Counterfactual checks on archived development observations, never P4 test observations."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import json
import numpy as np
import torch
from mc_rl.expert import Expert
from mc_rl.features import EpisodeMemory, vectorize
from mc_rl.macros import action_mask
from mc_rl.tasks import TASK_INDEX, get_task
from mc_rl.models import load_checkpoint, to_tensors
from scripts.export_route3 import annotate
from scripts.collect_route3 import sha

folder = next(Path("runs/teacher-table-01/run").glob('000*'))
rows = list(map(json.loads,(folder/"trace.jsonl").read_text().splitlines()))
audit = list(annotate(rows))
i = next(x["row"] for x in rows if "★lit" in x["milestones"])
anchor = next(x["before"] for x in rows if x["executed"]=="dig_down")
mem = EpisodeMemory()
mem.sealed = 1
e = Expert()
e.reset(get_task("survive_day"))
e.mem = mem
e.shaft_anchor = (anchor["x"],anchor["y"],anchor["z"])
t = SimpleNamespace(mem=mem,dig_anchor=e.shaft_anchor,events=Counter())
outputs = []
for j in range(i, i+3):
    t.state = rows[j]["before"]
    t.shaft_depth = anchor["y"]-t.state["y"]
    mem.last_macro = rows[j-1]["executed"]
    action = e._day_shelter(t.state, {}, t, "continue_shaft")
    outputs.append(action)
    if "★lit" in rows[j]['milestones']:
        t.events['torch_sealed'] += 1
    print("historical row",j, "actual", rows[j]["executed"], "recomputed",action,e.day_reason,
          "inventory",t.state["torch"],"light",t.state["light"])
assert outputs==["place_torch","sneak","sneak"] and e.day_reason=="torch_placed_stable"
with np.load(folder/"replays/teacher.npz") as f:
    print("mean RGB before/after/settled",f["frames"][i:i+3].mean((1,2,3)))
stable = [x['row'] for x in audit if "torch_placed_stable" in x["evidence"]]
assert stable == [i]
print("stable event rows only",stable)
p = Path("runs/p3-4-1796629944324/ppo/checkpoints/step-2048.pt")
model, _ = load_checkpoint(p)
print("P4 checkpoint", sha(p), model.config())
base = next(Path('runs/teacher-table-01/run/paired').glob('000*'))
with np.load(base/"demo-64.npz") as f:
    ids=np.arange(0,len(f['vec']),18)
    small = to_tensors({k:f[k][ids] for k in ("pov","vec","mask")}, "cpu")
    raw = [rows[j]['before'] for j in f["row_ids"][ids]]
vec = np.stack([vectorize(s,TASK_INDEX["survive_day"]) for s in raw])
np.testing.assert_array_equal(vec[:,:67],small['vec'].numpy())
wide=dict(small, vec=torch.as_tensor(vec),mask=torch.as_tensor(np.stack([action_mask(s) for s in raw])))
with torch.no_grad():
    y, v = model(small)
    z, w = model(wide)
    assert torch.equal(y,z[:,:33]) and torch.equal(v,w)
    print("fixed saved inputs",len(ids),"old policy max abs logit/value deviation",
          (y-z[:,:33]).abs().max().item(), (v-w).abs().max().item())
    print("argmax disagreements", (y.argmax(1)!=z.argmax(1)).sum().item())
