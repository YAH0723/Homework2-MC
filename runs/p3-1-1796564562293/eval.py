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
P3=ROOT.parent/"p3-0-1796561944836"
sys.path.insert(0,str(P3))
from p30_real import trace_attempt

MODELS={
    "old-bc":P3/"bc-targeted-full.pt",
    "new-bc":ROOT/"new-bc/bc.pt",
    "dagger":ROOT/"dagger/bc.pt",
    "ppo":ROOT/"ppo/last.pt",
}
DEV=(("wood",1824,75),("craft",1872,90),("shelter",1873,70),("wood",1871,75))
TEST=(("wood",1881,75),("craft",1882,90),("shelter",1883,70),("wood",1884,75))
PROGRESS={"wood":{"log1","log3"},"craft":{"log1","planks","stick","table","placed"},
          "shelter":{"dig1","dig2","dig3","sealed","stay"}}


def runner(model):
    @torch.no_grad()
    def choose(obs):
        inp=to_tensors({k:obs[k][None] for k in ("vec","pov","mask")},"cpu")
        logits,_=model(inp)
        p=logits[0].softmax(0)
        indices=p.topk(3).indices.tolist()
        choose.last=[["network",[[MACROS[j],float(p[j]),float(logits[0,j])] for j in indices],
                      int(inp["mask"].sum())]]
        return MACROS[int(logits[0].argmax())]
    return choose


def analyze(row,path):
    ticks=[json.loads(line) for line in path.read_text().splitlines()]
    hist=Counter(x["executed"] for x in ticks)
    no_effect=0
    zero_level=0
    longest=repeat=0
    prev=None
    for x in ticks:
        a,b=x["before"],x["after"]
        same_motion=hypot(b["x"]-a["x"],b["z"]-a["z"])<.15 and abs(b["y"]-a["y"])<.15
        same_camera=abs((b["yaw"]-a["yaw"]+180)%360-180)<.1 and abs(b["pitch"]-a["pitch"])<.1
        same_inventory=all(a[k]==b[k] for k in ("log","planks","stick","crafting_table","wooden_sword",
                                              "wooden_pickaxe","meat","dirt","hand","sealed"))
        useful_wait=x["executed"]=="sneak" and x["before"]["sealed"]>=1 and x["before"]["sky"]<.5
        repeated=x["executed"]==prev
        repeat=repeat+1 if repeated else 1
        longest=max(longest,repeat)
        zero_level+=x["executed"]=="look_level" and abs(a["pitch"])<=.01 and same_camera
        no_effect+=bool(repeated and same_motion and same_camera and same_inventory and not x["newly"] and not useful_wait)
        prev=x["executed"]
    return dict(task=row["task"],seed=row["seed"],cap=row["cap"],decisions=row["decisions"],
                reached=row["goal_met"],progress=bool(PROGRESS[row["task"]].intersection(row["milestones"])),
                milestones=row["milestones"],collected=row["collected"],score=row["score"],died=row["died"],
                death_cause=row["death_cause"],actions=hist,zero_level=zero_level,
                repeated_no_effect=no_effect,longest_same_action=longest,wall_s=row["wall_s"],
                peak_rss_mib=row["peak_tree_rss_mib"],birth=[ticks[0]["before"][k] for k in ("x","y","z")],
                input_substitutions=row["invalid"])


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("dev","independent"))
    cli.add_argument("--seconds",type=int,required=True)
    args=cli.parse_args()
    mode=args.stage
    started=monotonic()
    torch.set_num_threads(1)
    names=list(MODELS) if mode=="dev" else [json.loads((ROOT/"selection.json").read_text())["winner"]]
    models={key:runner(load_checkpoint(MODELS[key],"cpu")[0].eval()) for key in names}
    out=ROOT/mode
    out.mkdir()
    env=TaskEnv(make_base_factory("minerl",privileged=False),action_repeat=8,pov_size=64,record=True,record_every=3)
    rows={}
    results={}
    jobs=DEV if mode=="dev" else TEST
    try:
        for i,(task,seed,cap) in enumerate(jobs):
            assert seed not in EVAL_SEEDS
            order=names[i%len(names):]+names[:i%len(names)]
            for name in order:
                if monotonic()-started>args.seconds-45:
                    break
                tag=f"{name}-{task}-{seed}"
                row=trace_attempt(env,out/tag,task,seed,cap,policy=models[name],deadline=started+args.seconds-9)
                rows[tag]=row
                results[tag]=analyze(row,out/tag/"trace.jsonl")
    finally:
        env.close()
        summary=dict(runtime_s=round(monotonic()-started,2),attempts=results)
        (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    if mode=="dev":
        sizes=Counter(key.rsplit("-",2)[0] for key in results)
        matched=[(t,s) for t,s,c in jobs if all(f"{key}-{t}-{s}" in results for key in names)]
        if not matched:
            raise RuntimeError("No fully matched development cases")
        outcomes={}
        for key in names:
            runs=[results[f"{key}-{task}-{seed}"] for task,seed in matched]
            denom=sum(x["decisions"] for x in runs)
            outcomes[key]=dict(tasks=len(runs),reached=sum(x["reached"] for x in runs),
                               progressed=sum(x["progress"] for x in runs),score=sum(x["score"] for x in runs),
                               log=sum(x["collected"].get("log",0) for x in runs),
                               repeated_no_effect=sum(x["repeated_no_effect"] for x in runs)/denom,
                               zero_level=sum(x["zero_level"] for x in runs),decisions=denom,
                               deaths=sum(x["died"] for x in runs))
        def rank(key):
            s=outcomes[key]
            return s["reached"],s["progressed"],s["score"],s["log"],-s["deaths"],-s["repeated_no_effect"]
        winner=max(names,key=rank)
        selection=dict(winner=winner,rule="task completions, tasks with milestone progress, total official short-task score, logs, fewer deaths, lower no-effect repetition",
                       matched_cases=matched,completed_by_model=sizes,statistics=outcomes)
        (ROOT/"selection.json").write_text(json.dumps(selection,indent=2,ensure_ascii=False)+"\n")
        print("SELECTED",json.dumps(selection,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()

