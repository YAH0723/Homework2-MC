import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import monotonic

import torch
from mc_rl.macros import MACROS
from mc_rl.models import load_checkpoint,to_tensors
from mc_rl.task_env import TaskEnv,make_base_factory
from survive_day.constants import DAY_COMPLETION_STEPS,EVAL_SEEDS

R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/"p3-0-1796561944836"))
from p30_real import trace_attempt

BASE=R.parent/"p3-2-1796567629077"/"dagger"/"bc.pt"
DEVELOPMENT=(2031,2032)
INDEPENDENT=(2041,)
OBS=("vec","pov","mask")

def dump(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=lambda x:x.item())+"\n",encoding="utf-8")

def policy(model):
    @torch.no_grad()
    def choose(obs):
        tb=to_tensors({k:obs[k][None] for k in OBS},"cpu")
        p=model(tb)[0][0].softmax(0)
        choose.last=[["network",[(MACROS[k],float(p[k])) for k in p.topk(3).indices.tolist()]]]
        return MACROS[int(p.argmax())]
    return choose

def run_case(env,folder,seed,model,cap):
    assert seed not in EVAL_SEEDS
    r=trace_attempt(env,folder,"survive_day",seed,3000,policy=policy(model),deadline=monotonic()+cap)
    rows=[json.loads(x) for x in (folder/"trace.jsonl").read_text().splitlines()]
    start=0
    for i,row in enumerate(rows):
        if row["newly"]:
            start=i+1
    k=0
    runs=[]
    for i in range(1,len(rows)+1):
        if i==len(rows) or rows[k]["executed"]!=rows[i]["executed"]:
            a,b=rows[k],rows[i-1]
            runs.append(dict(action=a["executed"],length=i-k,from_tick=a["tick"],to_tick=b["tick"],
                            before=a["before"],after=b["after"]))
            k=i
    def maximum(keys):
        return {k:max(row["after"][k] for row in rows) for k in keys}
    r.update(completed_day=not r["died"] and r["survival_steps"]>=DAY_COMPLETION_STEPS,
             repeat=8,early_wall_stop=not r["ended"] and r["survival_steps"]<DAY_COMPLETION_STEPS,
             max_inventory=maximum(("log","planks","stick","crafting_table","wooden_pickaxe","wooden_sword","meat","sealed")),
             minimum_food=min(row["after"]["food"] for row in rows),
             longest_macro_runs=sorted(runs,key=lambda x:x["length"],reverse=True)[:5],
             final_nonprogress_decisions=len(rows)-start,
             final_nonprogress_actions=Counter(row["executed"] for row in rows[start:]),
             actual_food_uses=sum(row["executed"]=="eat" and row["after"]["meat"]<row["before"]["meat"] and
                                  row["after"]["food"]>row["before"]["food"] for row in rows))
    dump(folder/"full-result.json",r)
    print("SURVIVE",json.dumps({k:r[k] for k in ("seed","survival_steps","life","food","death_cause",
         "decisions","ended","completed_day","milestones","max_inventory","early_wall_stop")}),flush=True)
    return r

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=("baseline","baseline-cont","comparison","comparison2"),required=True)
    p.add_argument("--seconds",type=int,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    root=R/args.phase
    root.mkdir()
    if args.phase=="baseline":
        plan=[("start",BASE,s) for s in DEVELOPMENT]
    elif args.phase=="baseline-cont":
        plan=[("start",BASE,DEVELOPMENT[1])]
    else:
        choice=json.loads((R/"shortlist.json").read_text())
        plan=[(role,Path(weight),DEVELOPMENT[1] if args.phase=="comparison2" else seed)
              for role,weight,seed in choice["plan"]]
    # Ordinary unprivileged Minecraft, repeat=8 for matched research curves.
    env=TaskEnv(make_base_factory("minerl",privileged=False),pov_size=64,action_repeat=8,
                record=True,record_every=1)
    begun=monotonic()
    cases=[]
    try:
        for i,(role,weight,seed) in enumerate(plan):
            remain=args.seconds-(monotonic()-begun)
            if remain<100:
                break
            per_case=max(90,(remain-30)/max(1,len(plan)-i))
            model,_=load_checkpoint(weight,"cpu")
            assert model.zero_level_mask
            result=run_case(env,root/f"{role}-{seed}",seed,model.eval(),per_case)
            cases.append({**result,"role":role,"checkpoint":str(weight)})
            dump(root/"progress.json",cases)
    finally:
        env.close()
        dump(root/"summary.json",dict(wall_s=round(monotonic()-begun,2),attempts=cases))

if __name__=="__main__":
    main()
