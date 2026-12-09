import json
from pathlib import Path
import sys

R=Path(__file__).resolve().parent
P33=R.parent/"p3-3-1796575603611"
ROOT=R.parent.parent
DEV_SEED=2032
INDEPENDENT=(2141,2142,2143)

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def write(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def rel(p):
    return str(p.relative_to(ROOT))

if sys.argv[1]=="shortlist":
    p=R/"ppo/retention.json"
    options={}
    if p.exists():
        probes=read(p)
        ref=probes["dagger"]["history"]
        for key,values in probes.items():
            path=R/"ppo/checkpoints"/f"{key}.pt"
            if not key.startswith("step-") or not path.exists():
                continue
            step=int(key.split("-")[1])
            if step<512:
                continue
            options[key]={"history":values["history"],"survive_day":values["survive_day"],"step":step,
                          "within_0_06":values["history"]>=ref-.06,"checkpoint":rel(path)}
    ranked=sorted(options.values(),key=lambda a:(a["within_0_06"],a["history"]+.35*a["survive_day"],a["step"]),reverse=True)
    ppo=ranked[0] if ranked else None
    plan=[["dagger",rel(R/"dagger/bc.pt"),DEV_SEED]]
    if ppo:
        plan.append(["ppo",ppo["checkpoint"],DEV_SEED])
    write(R/"shortlist.json",dict(plan=plan,ppo_candidates=ranked,ppo_candidate=ppo,rule="prefer historical loss within 0.06, then historical plus 0.35 times survive_day probability"))
    print("SHORTLIST",json.dumps(plan),flush=True)
else:
    previous=read(P33/"comparison2/summary.json")
    baseline=next(x for x in previous["attempts"] if x["role"]=="dagger" and x["seed"]==DEV_SEED)
    baseline={**baseline,"role":"p33","checkpoint":rel(P33/"dagger/bc.pt"),"historical_control":True}
    p=R/"comparison/summary.json"
    new=read(p)["attempts"] if p.exists() else []
    def skill(record):
        inv=record["max_inventory"]
        return sum(inv[k]>0 for k in ("log","planks","crafting_table","wooden_pickaxe","wooden_sword","sealed"))
    rows=[baseline,*new]
    def rank(x):
        full=x["completed_day"] and x["ended"]
        ticks=x["survival_steps"]
        return (full, skill(x) if full else ticks, ticks if full else skill(x), not x["died"])
    ranking=sorted(rows,key=rank,reverse=True)
    top=ranking[0]
    write(R/"selection.json",dict(selected=top["role"],selected_checkpoint=top["checkpoint"],
             rule="natural full day, then skill count for full-day ties or survival ticks otherwise",
             independent_seeds=INDEPENDENT,dev_seed=DEV_SEED,ranking=ranking))
    print("SELECTED",top["role"],top["survival_steps"],top["checkpoint"],flush=True)
