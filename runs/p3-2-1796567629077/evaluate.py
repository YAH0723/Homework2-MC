import argparse
from collections import Counter
import json
from math import hypot
from pathlib import Path
import sys
from time import monotonic

import torch

from mc_rl.macros import MACROS
from mc_rl.models import load_checkpoint,to_tensors
from mc_rl.task_env import TaskEnv,make_base_factory
from survive_day.constants import EVAL_SEEDS

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"p3-0-1796561944836"))
from p30_real import trace_attempt

DEV=(("wood",1931,85),("craft",1932,85),("shelter",1933,85))
INDEPENDENT=(("wood",1941,85),("craft",1942,85),("shelter",1943,85))
torch.set_num_threads(1)
OBS=("vec","pov","mask")

def choose_macro(model):
    @torch.no_grad()
    def pick(obs):
        tensors=to_tensors({k:obs[k][None] for k in OBS},"cpu")
        logits=model(tensors)[0][0]
        p=logits.softmax(0)
        pick.last=[["network", [[MACROS[j],float(p[j])] for j in p.topk(3).indices.tolist()]]]
        return MACROS[int(p.argmax())]
    return pick

def measure(folder,result):
    hist=Counter()
    zero=0
    previous=None
    longest=streak=0
    rows=[json.loads(line) for line in (folder/"trace.jsonl").read_text().splitlines()]
    for row in rows:
        a,b=row["before"],row["after"]
        action=row["executed"]
        same=(hypot(b["x"]-a["x"],b["z"]-a["z"])<.15 and abs(b["y"]-a["y"])<.15
              and abs((b["yaw"]-a["yaw"]+180)%360-180)<.1 and abs(b["pitch"]-a["pitch"])<.1
              and all(a[k]==b[k] for k in ("log","planks","stick","crafting_table","wooden_pickaxe","meat","dirt","sealed","hand")))
        safe_wait=action=="sneak" and a["sealed"]>=1 and a["sky"]<.5
        repeated=action==previous and same and not safe_wait and not row["newly"]
        zero+=action=="look_level" and a["pitch"]==0
        if repeated:
            hist[action]+=1
            streak+=1
            longest=max(streak,longest)
        else:
            streak=0
        previous=action
    last=rows[-1]["after"]
    return {**result,"zero_level":zero,"ineffective_repeated":sum(hist.values()),"ineffective_hist":hist,
            "longest_ineffective":longest,"final_inventory":{k:last[k] for k in
              ("log","planks","crafting_table","meat","dirt","sealed")},
            "birth":{k:rows[0]["before"][k] for k in ("x","y","z")},
            "water_decisions":sum(r["before"]["air"]<299 for r in rows)}

def selection(root,rows,roles,evidence):
    result={}
    for role in roles:
        rr=[r for r in rows if r["candidate"]==role]
        if len(rr)!=len(DEV):
            continue
        result[role]=dict(success=sum(r["goal_met"] for r in rr),progress=sum(any(not k.startswith("★") for k in r["milestones"]) for r in rr),
             milestones=sum(sum(not k.startswith("★") for k in r["milestones"]) for r in rr),logs=sum(r["collected"].get("log",0) for r in rr),
             ineffective=sum(r["ineffective_repeated"] for r in rr),steps=sum(r["decisions"] for r in rr))
    def rank(role):
        r=result[role]
        return (r["success"],r["progress"],r["milestones"],r["logs"],-r["ineffective"]/r["steps"],
                {"initial":2,"dagger":1,"ppo":0}[role])
    if len(result)==len(roles):
        best=max(result,key=rank)
        if not any(r["progress"] for r in result.values()):
            best="initial"
    elif "initial" in result:
        best="initial"
    else:
        best=None
    s=dict(selected=best,weights=evidence["weights"].get(best),matched=(len(result)==len(roles)),
           dev=result,rule="Rank real successes, cases with a milestone, total milestones, logs, "
           "then no-effect repetition; default to initial if no milestone or comparison incomplete.")
    (root/"selection.json").write_text(json.dumps(s,indent=2)+"\n")
    print("SELECTION",json.dumps(s),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("dev","independent"))
    p.add_argument("--seconds",type=int,required=True)
    args=p.parse_args()
    started=monotonic()
    end=started+args.seconds
    evidence=json.loads((ROOT/"retention.json").read_text())
    if args.phase=="dev":
        roles=list(evidence["weights"])
        cases=DEV
    else:
        sel=json.loads((ROOT/"selection.json").read_text())
        if not sel["selected"] or not sel["matched"]:
            return
        roles=[sel["selected"]]
        cases=INDEPENDENT
    root=ROOT/args.phase
    root.mkdir()
    policies={k:choose_macro(load_checkpoint(evidence["weights"][k],"cpu")[0].eval()) for k in roles}
    env=TaskEnv(make_base_factory("minerl",privileged=False),action_repeat=8,pov_size=64,record=True,record_every=4)
    attempts=[]
    try:
        for i,(task,seed,cap) in enumerate(cases):
            order=roles[i%len(roles):]+roles[:i%len(roles)]
            for role in order:
                assert seed not in EVAL_SEEDS
                if monotonic()>end-35:
                    return
                folder=root/f"{role}-{task}-{seed}"
                result=trace_attempt(env,folder,task,seed,cap,policy=policies[role],deadline=end-18)
                data=measure(folder,result)
                attempts.append({**data,"candidate":role,"within_deadline":monotonic()<end-15})
                (root/"progress.json").write_text(json.dumps(attempts,indent=2,default=lambda x:x.item())+"\n")
    finally:
        env.close()
        (root/"summary.json").write_text(json.dumps(dict(attempts=attempts,wall_s=round(monotonic()-started,2)),
                                       indent=2,default=lambda x:x.item())+"\n")
        if args.phase=="dev":
            selection(ROOT,[r for r in attempts if r["within_deadline"]],roles,evidence)

if __name__=="__main__":
    main()
