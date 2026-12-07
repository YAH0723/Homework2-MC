import argparse
import json
import subprocess
import sys
from collections import Counter
from statistics import median
from pathlib import Path

R=Path(__file__).resolve().parent
P32=R.parent/"p3-2-1796567629077"
def load(p):
    return json.loads(p.read_text(encoding="utf-8"))
def save(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
def shorten(p):
    return str(p.relative_to(R.parent.parent))

BASE=shorten(P32/"dagger/bc.pt")
DAG=shorten(R/"dagger/bc.pt")
p=argparse.ArgumentParser()
p.add_argument("stage",choices=("shortlist","select"))
args=p.parse_args()
if args.stage=="shortlist":
    baseline=load(R/"baseline/summary.json")
    if len(baseline["attempts"])<2 and not (R/"baseline-cont").exists():
        subprocess.run(["bash",str(R/"baseline-resume.sh"),R.name],check=False)
        subprocess.run([sys.executable,str(R/"repair_baseline.py")],check=True)
    data=load(R/"ppo/retention.json")
    valid={k:v for k,v in data.items() if k.startswith("step-") and int(k.split("-")[1])>=512
            and (R/f"ppo/checkpoints/{k}.pt").exists()}
    role=max(valid,key=lambda k:(.6*valid[k]["history"]+.4*valid[k]["survive_day"],-int(k.split("-")[1]))) if valid else None
    plan=[["dagger",DAG,2031]]
    if role is not None:
        plan.append(["ppo",shorten(R/f"ppo/checkpoints/{role}.pt"),2031])
    save(R/"shortlist.json",dict(plan=plan,ppo_checkpoint=role,rule="0.6 historical teacher probability + 0.4 true survive_day teacher probability on fixed training probes; select a single snapshot for real development"))
else:
    baseline=load(R/"baseline/summary.json")["attempts"]
    comparison_path=R/"comparison/summary.json"
    comparison=load(comparison_path) if comparison_path.exists() else dict(attempts=[],wall_s=0)
    comp=comparison["attempts"]
    if len(comp)==2 and all(not x["completed_day"] and "shelter" not in x["milestones"] for x in comp):
        if not (R/"comparison2/summary.json").exists():
            subprocess.run(["bash",str(R/"comparison-extra.sh"),R.name],check=False)
        extra=R/"comparison2/summary.json"
        if extra.exists():
            x=load(extra)
            save(R/"comparison/matched-2031-summary.json",comparison)
            comp=comp+x["attempts"]
            save(comparison_path,dict(attempts=comp,wall_s=comparison["wall_s"]+x["wall_s"]))
    all_cases=baseline+comp
    roles=list(dict.fromkeys(x["role"] for x in all_cases if x["seed"]==2031))
    shared=[]
    for seed in (2031,2032):
        if all(any(x["seed"]==seed and x["role"]==role for x in all_cases) for role in roles):
            shared.append(seed)
    scores={}
    for role in roles:
        rows=[x for x in all_cases if x["role"]==role and x["seed"] in shared]
        stats=Counter(k for x in rows for k in x["milestones"])
        actual=sum(stats[k] for k in ("log1","table","shelter","fed"))
        scores[role]=dict(role=role,completed_day=sum(x["completed_day"] for x in rows),
            ticks=median(x["survival_steps"] for x in rows),actual=actual,life=median(x["life"] for x in rows),
            food=median(x["food"] for x in rows),milestones=dict(stats),early_wall_stop=any(x["early_wall_stop"] for x in rows),
            seeds=shared,checkpoint=BASE if role=="start" else rows[0]["checkpoint"])
    ranking=sorted(scores.values(),key=lambda x:(x["completed_day"],x["ticks"],x["actual"],x["life"],x["food"],x["role"]=="start"),reverse=True)
    selected=ranking[0]
    save(R/"selection.json",dict(selected=selected["role"],selected_checkpoint=selected["checkpoint"],ranked_seeds=shared,
         rule="Rank complete days, median observed ticks, skill milestones, life and food on shared development maps. Run 2032 for both new candidates when the 2031 pairs have neither a complete day nor shelter and budget remains.",
         ranking=ranking))
    print("SELECTED",selected["role"],selected["checkpoint"],flush=True)
