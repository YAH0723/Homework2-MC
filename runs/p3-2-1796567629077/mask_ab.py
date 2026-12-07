import json
from collections import Counter
from math import hypot
from pathlib import Path
import sys
from time import monotonic

import torch
from mc_rl.macros import MACROS
from mc_rl.models import load_checkpoint,to_tensors,save_checkpoint
from mc_rl.task_env import TaskEnv,make_base_factory
ROOT=Path(__file__).resolve().parent
P31=ROOT.parent/"p3-1-1796564562293"
sys.path.insert(0,str(ROOT.parent/"p3-0-1796561944836"))
from p30_real import trace_attempt

torch.set_num_threads(1)
out=ROOT/"mask-ab"
out.mkdir()
started=monotonic()
weights=P31/"dagger/bc.pt"
models={k:load_checkpoint(weights,"cpu")[0].eval() for k in ("original","zero")}
models["zero"].zero_level_mask=True
env=TaskEnv(make_base_factory("minerl",privileged=False),action_repeat=8,pov_size=64,
            record=True,record_every=3)
cases={}
def policy(model):
    @torch.no_grad()
    def choose(obs):
        b=to_tensors({k:obs[k][None] for k in ("vec","pov","mask")},"cpu")
        z,_=model(b)
        p=z[0].softmax(0)
        top=p.topk(3).indices.tolist()
        choose.last=[["network", [[MACROS[j],float(p[j]),float(z[0,j])] for j in top],
                      int(model.policy_mask(b).sum())]]
        return MACROS[int(z[0].argmax())]
    return choose
def measure(folder,result):
    rs=[json.loads(x) for x in (folder/"trace.jsonl").read_text().splitlines()]
    pointless=Counter()
    prev=None
    for x in rs:
        a,b=x["before"],x["after"]
        unchanged=hypot(b["x"]-a["x"],b["z"]-a["z"])<.15 and abs(b["y"]-a["y"])<.15
        unchanged&=abs((b["yaw"]-a["yaw"]+180)%360-180)<.1 and abs(b["pitch"]-a["pitch"])<.1
        unchanged&=all(a[k]==b[k] for k in ("log","planks","stick","crafting_table","wooden_pickaxe","meat","dirt","sealed","hand"))
        legit_wait=x["executed"]=="sneak" and a["sealed"]>=1 and a["sky"]<.5
        if x["executed"]==prev and unchanged and not legit_wait and not x["newly"]:
            pointless[prev]+=1
        prev=x["executed"]
    result.update(zero_level=sum(x["executed"]=="look_level" and x["before"]["pitch"]==0 for x in rs),
                  pointless=pointless, pointless_total=sum(pointless.values()),
                  birth={k:rs[0]["before"][k] for k in ("x","y","z")})
    return result
try:
    for j,(task,seed,cap) in enumerate((("wood",1881,70),("shelter",1883,67))):
        order=("original","zero") if j==0 else ("zero","original")
        for name in order:
            folder=out/f"{name}-{task}-{seed}"
            r=trace_attempt(env,folder,task,seed,cap,policy=policy(models[name]))
            cases[folder.name]=measure(folder,r)
finally:
    env.close()
    (out/"summary.json").write_text(json.dumps(dict(runtime_s=round(monotonic()-started,2),attempts=cases),indent=2)+"\n")
s={}
for name in models:
    cs=[v for k,v in cases.items() if k.startswith(name+"-")]
    s[name]=dict(n=len(cs),steps=sum(x["decisions"] for x in cs),progress=sum(bool(x["milestones"]) for x in cs),
                 complete=sum(x["goal_met"] for x in cs),zero=sum(x["zero_level"] for x in cs),
                 repeated=sum(x["pointless_total"] for x in cs)/max(1,sum(x["decisions"] for x in cs)))
a,b=s["original"],s["zero"]
adopt=(a["n"]==b["n"]==2 and b["zero"]==0 and b["progress"]>=a["progress"] and b["complete"]>=a["complete"]
       and (b["progress"]>a["progress"] or a["repeated"]-b["repeated"]>=.10))
result=dict(adopt=adopt,rule="no progress/completion regression, and more progress or at least 10 points less no-effect repetition",
            metrics=s)
for role,model in models.items():
    save_checkpoint(ROOT/f"start-{role}.pt",model,dict(source=str(weights),role=role))
(ROOT/"mask-decision.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result),flush=True)

