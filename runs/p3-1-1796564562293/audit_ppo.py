import json
import math
from pathlib import Path
from collections import Counter
import torch
from mc_rl.models import load_checkpoint
root=Path(__file__).resolve().parent
p=root/"ppo"
lines=lambda f:[json.loads(s) for s in f.read_text().splitlines() if s]
ms=lines(p/"metrics.jsonl")
actor=[m for m in ms if not m["value_only"]]
ep=lines(p/"episodes.jsonl")
a,_=load_checkpoint(root/"dagger/bc.pt","cpu")
b,m=load_checkpoint(p/"last.pt","cpu")
old=a.pi.state_dict()
delta=math.sqrt(sum((t-old[k]).square().sum().item() for k,t in b.pi.state_dict().items()))
out=dict(first_update=ms[0]["update"],last_update=ms[-1]["update"],head_delta=delta,
         decisions=ms[-1]["decision_steps"],ticks=ms[-1]["ticks"],episodes=len(ep),
         by_task=Counter(x["task"] for x in ep),milestones=Counter(x for e in ep for x in e["milestones"]),
         bc_valid=sorted({x["bc_valid_frac"] for x in actor}),
         bc_loss_range=[min(m["bc_loss"] for m in actor),max(m["bc_loss"] for m in actor)],
         policy_updates=len(actor),
         finite=all(math.isfinite(m[k]) for m in actor for k in ("pg_loss","vf_loss","grad_norm","bc_loss")),
         last_coef=ms[-1]["bc_coef"])
print(json.dumps(out,ensure_ascii=False))
(root/"ppo-completed-audit.json").write_text(json.dumps(out,indent=2)+"\n")

