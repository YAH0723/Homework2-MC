import json
import math
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from mc_rl.imitation import bc_step,load_demos
from mc_rl.macros import MACROS,NUM_MACROS
from mc_rl.models import load_checkpoint,save_checkpoint,to_tensors

ROOT=Path(__file__).resolve().parent
P3=ROOT.parent/"p3-0-1796561944836"
sys.path.insert(0,str(P3))
import compare_bc as historical
historical.ROOT=ROOT
KEYS=("vec","pov","mask","labels","groups")
OBS=KEYS[:3]
base_path=P3/"data-targeted-full.npz"
base=load_demos([base_path])
late_food=P3/"food-final-fragments.npz"
late_data=load_demos([late_food])
rng=np.random.default_rng(27)
torch.manual_seed(27)
torch.set_num_threads(1)
started=monotonic()
out=ROOT/"new-bc"
out.mkdir()
parts=[]
source_counts={}
provenance=[]
for npz in sorted((ROOT/"bc-a-collection").glob("*/demo.npz")):
    data,entries=historical.load_attempt(npz,"new_rule_teacher")
    raw=[json.loads(line) for line in npz.with_name("trace.jsonl").read_text().splitlines()]
    by_step={x["decision"]:x for x in raw}
    kept=[]
    for i,entry in enumerate(entries):
        proofs=entry["witnesses"]
        if not proofs:
            continue
        step=int(entry["uid"].rsplit(":",1)[-1])
        row=by_step[step]
        ray=row.get("ray") or {}
        nearby_ray=any((by_step.get(step+k,{}).get("ray") or {}).get("type") in
                       {"log","Cow","Pig","Sheep","Chicken","Rabbit"} for k in (0,1,2))
        aligns=[ev[2] for ev in row.get("events",[]) if ev[0]=="align"]
        direct=any(w["direct"] for w in proofs)
        recovery=any(w["reason"]=="verified_local_displacement_after_stall" for w in proofs)
        observable=bool(ray.get("type")=="log" or nearby_ray or
                        (aligns and abs(aligns[-1])<=45 and row["after"]["yaw"]!=row["before"]["yaw"]))
        if not (direct or recovery or observable):
            continue
        kept.append(i)
        provenance.append(dict(uid=entry["uid"],task=entry["task"],seed=entry["seed"],
                               macro=entry["action"],direct=direct,recovery=recovery,
                               forward_view_proxy=observable,witnesses=proofs))
    if kept:
        parts.append({k:data[k][np.array(kept,dtype=int)] for k in KEYS})
    source_counts[npz.parent.name]=dict(raw=len(entries),kept=len(kept))
parts.append(late_data)
new={k:np.concatenate([d[k] for d in parts]) for k in KEYS}
np.savez_compressed(out/"new-teacher-fragments.npz",**new)
with (out/"provenance.jsonl").open("w") as f:
    for row in provenance:
        f.write(json.dumps(row,ensure_ascii=False)+"\n")
all_data={k:np.concatenate((base[k],new[k])) for k in KEYS}
np.savez_compressed(out/"aggregated.npz",**all_data)
model,_=load_checkpoint(P3/"bc-targeted-full.pt","cpu")
before={k:t.detach().clone() for k,t in model.pi.state_dict().items()}
n=len(base["labels"])
y=all_data["labels"]
counts=np.bincount(y,minlength=NUM_MACROS)
freq=counts/len(y)
w=np.where(counts>0,1/np.sqrt(np.maximum(freq,1e-7)),0.)
w=torch.as_tensor(w/(w*freq).sum(),dtype=torch.float32)
opt=torch.optim.Adam(model.parameters(),lr=.00015)
losses=[]
for _ in range(80):
    idx=np.concatenate((rng.choice(n,32,replace=False),n+rng.choice(len(new["labels"]),32,replace=True)))
    model.train()
    loss=bc_step(model,opt,to_tensors({k:all_data[k][idx] for k in OBS},"cpu"),torch.from_numpy(y[idx]),w)
    if not np.isfinite(loss):
        raise FloatingPointError("non-finite BC loss")
    losses.append(loss)
save_checkpoint(out/"bc.pt",model,dict(stage="p31_new_bc",updates=80))
result=dict(retained_base_rows=n,real_rule_teacher=source_counts,postlocked_p3_food_rows=len(late_data["labels"]),
            new_rows=len(new["labels"]),combined_rows=len(y),new_action_support=Counter(MACROS[i] for i in new["labels"]),
            new_world_support=Counter(new["groups"].tolist()),loss_first=losses[0],loss_last=losses[-1],
            actor_delta=math.sqrt(sum((t-before[k]).square().sum().item() for k,t in model.pi.state_dict().items())),
            updates=80,runtime_s=monotonic()-started)
(out/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
print("NEW BC",json.dumps(result,ensure_ascii=False),flush=True)

