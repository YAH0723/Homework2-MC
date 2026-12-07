import json
import math
from collections import Counter
from pathlib import Path

import torch
from mc_rl.models import load_checkpoint

ROOT=Path(__file__).resolve().parent
P3=ROOT.parent/"p3-0-1796561944836"
BASE=ROOT.parent.parent

def get(path):
    return json.loads(path.read_text())

def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def summarize(rows):
    decisions=sum(m["decisions"] for m in rows)
    return dict(attempts=len(rows),progressed=sum(m["progress"] for m in rows),reached=sum(m["reached"] for m in rows),
                logs=sum(m["collected"].get("log",0) for m in rows),
                no_effect=sum(m["repeated_no_effect"] for m in rows)/max(1,decisions),
                deaths=sum(m["died"] for m in rows),decisions=decisions,
                death_causes=Counter(m["death_cause"] or "未死亡" for m in rows))

torch.set_num_threads(1)
a=get(ROOT/"new-bc/result.json")
dag=get(ROOT/"dagger/result.json")
look=get(ROOT/"look-level-diagnosis.json")
metrics=lines(ROOT/"ppo/metrics.jsonl")
policy=[x for x in metrics if not x["value_only"]]
last=metrics[-1]
ppo_before,_=load_checkpoint(ROOT/"dagger/bc.pt","cpu")
ppo_after,after_meta=load_checkpoint(ROOT/"ppo/last.pt","cpu")
before=ppo_before.pi.state_dict()
delta=math.sqrt(sum((t-before[k]).square().sum().item() for k,t in ppo_after.pi.state_dict().items()))
td=get(ROOT/"dev/summary.json")
ind=get(ROOT/"independent/summary.json")
select=get(ROOT/"selection.json")
ep=lines(ROOT/"ppo/episodes.jsonl")
phasewall={name:int(t) for name,t in (x.split() for x in (ROOT/"real-wall.tsv").read_text().splitlines() if x.strip())}
for stage,path in (("path_a","bc-a-collection"),("dev","dev"),("independent","independent")):
    phasewall[stage]=max(phasewall[stage],get(ROOT/path/"summary.json")["runtime_s"])
data=dict(path_a=a,dagger=dag,look_level=look,
          ppo=dict(decisions=last["decision_steps"],ticks=last["ticks"],episodes=last["episodes"],
                   actor_updates=len(policy),value_updates=len(metrics)-len(policy),actor_head_l2=delta,
                   last_rollout=last["update"],weight_metadata=after_meta,
                   bc_valid_range=[min(x["bc_valid_frac"] for x in policy),max(x["bc_valid_frac"] for x in policy)],
                   bc_loss_range=[min(x["bc_loss"] for x in policy),max(x["bc_loss"] for x in policy)],
                   finite=all(math.isfinite(x[k]) for x in policy for k in ("pg_loss","vf_loss","bc_loss","grad_norm")),
                   training_episode_count_by_task=Counter(x["task"] for x in ep),
                   training_milestones_by_task={t:[x["milestones"] for x in ep if x["task"]==t] for t in sorted({x["task"] for x in ep})}),
          development=td,selected=select,independent=ind,
          independent_summary=summarize(list(ind["attempts"].values())),phase_wall_seconds=phasewall,
          total_real_seconds=sum(phasewall.values()))
data["all_real_decisions"]=sum(s["decisions"] for s in dag["segments"])+last["decision_steps"]+sum(
    x["decisions"] for x in td["attempts"].values())+data["independent_summary"]["decisions"]+sum(
    x["decisions"] for x in get(ROOT/"bc-a-collection/summary.json")["attempts"])
(rootname,winner)=(ROOT.name,select["winner"])
data["winner_weight"]={"old-bc":P3/"bc-targeted-full.pt","new-bc":ROOT/"new-bc/bc.pt",
                       "dagger":ROOT/"dagger/bc.pt","ppo":ROOT/"ppo/last.pt"}[winner].relative_to(BASE).as_posix()
(ROOT/"p31-evidence.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str)+"\n")
print("PPO",json.dumps({k:v for k,v in data["ppo"].items() if k not in ("weight_metadata","training_milestones_by_task")}))
print("DEV",json.dumps(select["statistics"],ensure_ascii=False))
print("INDEPENDENT",json.dumps(data["independent_summary"],ensure_ascii=False))
print("WALL",json.dumps(phasewall),sum(phasewall.values()))

