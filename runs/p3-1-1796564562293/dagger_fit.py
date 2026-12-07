"""Finish fitting saved real DAgger rows without replaying any game decisions."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch
from mc_rl.imitation import bc_step,load_demos
from mc_rl.macros import MACROS,NUM_MACROS
from mc_rl.models import load_checkpoint,save_checkpoint,to_tensors
from mc_rl.render import render_all_replays

root=Path(__file__).resolve().parent
out=root/"dagger"
p3=root.parent/"p3-0-1796561944836"
keys=("vec","pov","mask","labels","groups")
obs=keys[:3]
torch.set_num_threads(1)
torch.manual_seed(27)
rng=np.random.default_rng(27)
started=monotonic()
old=load_demos([out/"retained-original.npz"])
valid_rows=[]
parts=[]
segments=[]
log=(root/"dagger.log").read_text()
for path in sorted(out.glob("*-[0-9]*.npz")):
    data=load_demos([path])
    trace=[json.loads(x) for x in (out/(path.stem+".jsonl")).read_text().splitlines()]
    keep=data["labels"]>=0
    assert len(trace)==len(keep)
    assert np.all(data["mask"][np.flatnonzero(keep),data["labels"][keep]])
    parts.append({k:data[k][keep] for k in keys})
    valid_rows.extend(row for i,row in enumerate(trace) if keep[i])
    task,seed=path.stem.split("-")
    pattern=r"'task': '"+task+r"', 'seed': "+seed+r".*?'wall_s': ([0-9.]+)"
    match=re.search(pattern,log)
    segments.append(dict(task=task,seed=int(seed),decisions=len(trace),valid=int(keep.sum()),
                         student_executed=sum(x["who"]=="student" for x in trace),
                         teacher_executed=sum(x["who"]=="teacher" for x in trace),
                         complete_episodes=max(row["episode"] for row in trace),
                         sampling_s=float(match[1]) if match else None))
new={k:np.concatenate([x[k] for x in parts]) for k in keys}
assert len(new["labels"])==len(valid_rows)>0 and len(segments)==4
agg={k:np.concatenate((old[k],new[k])) for k in keys}
np.savez_compressed(out/"aggregated.npz",**agg)
correction=np.array([i for i,x in enumerate(valid_rows) if x["zero_level_state"] and x["teacher"]!="look_level"],
                    dtype=np.int64)
probe=[x for x in valid_rows if x["zero_level_state"]]
direct=[x for x in probe if x["who"]=="teacher" and x["teacher"]!="look_level"]
model,_=load_checkpoint(p3/"bc-targeted-full.pt","cpu")
def agrees():
    if not len(correction):
        return None
    model.eval()
    with torch.no_grad():
        logits,_=model(to_tensors({k:new[k][correction] for k in obs},"cpu"))
    return float(np.mean(logits.argmax(1).numpy()==new["labels"][correction]))
pre=agrees()
before={k:t.detach().clone() for k,t in model.pi.state_dict().items()}
counts=np.bincount(agg["labels"],minlength=NUM_MACROS)
f=counts/len(agg["labels"])
w=np.where(counts>0,1/np.sqrt(np.maximum(f,1.e-7)),0.)
w=torch.as_tensor(w/(w*f).sum(),dtype=torch.float32)
opt=torch.optim.Adam(model.parameters(),lr=.00015)
losses=[]
n=len(old["labels"])
for _ in range(80):
    model.train()
    focus=rng.choice(correction,8,replace=len(correction)<8) if len(correction) else np.empty(0,dtype=int)
    idx=np.concatenate((rng.choice(n,32,replace=False),n+rng.choice(len(new["labels"]),32-len(focus)),n+focus))
    loss=bc_step(model,opt,to_tensors({k:agg[k][idx] for k in obs},"cpu"),torch.from_numpy(agg["labels"][idx]),w)
    if not np.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    losses.append(loss)
save_checkpoint(out/"bc.pt",model,dict(stage="p31_dagger",round=1,updates=80))
delta=math.sqrt(sum((t-before[k]).square().sum().item() for k,t in model.pi.state_dict().items()))
summary=dict(segments=segments,original_path=str(p3/"data-targeted-full.npz"),original_rows=n,
             original_sha256=hashlib.sha256((out/"retained-original.npz").read_bytes()).hexdigest(),
             valid_new=len(new["labels"]),combined_rows=len(agg["labels"]),
             valid_student_disagreements=sum(x["who"]=="student" and x["student"]!=x["teacher"] for x in valid_rows),
             zero_level_states=len(probe),zero_level_student_executed=sum(x["who"]=="student" for x in probe),
             matched_correction_states=len(correction),zero_level_teacher_hist=Counter(x["teacher"] for x in probe),
             executed_corrections=len(direct),executed_corrections_with_effect=sum(x["effect"]["meaningful"] for x in direct),
             examples=direct[:8],correction_train_agreement_before=pre,correction_train_agreement_after=agrees(),
             actor_delta=delta,loss_first=losses[0],loss_last=losses[-1],updates=80,
             offline_recovery_fit_s=round(monotonic()-started,2))
temp=out/"result.tmp"
temp.write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
temp.replace(out/"result.json")
render_all_replays(out)
print("DAgger recovered without recollecting",json.dumps({k:v for k,v in summary.items() if k!="examples"}),flush=True)

