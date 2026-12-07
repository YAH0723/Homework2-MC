import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/"p3-1-1796564562293"
def j(path):
    return json.loads(path.read_text())
def jl(path):
    return [json.loads(t) for t in path.read_text().splitlines()] if path.exists() else []
def proc(path):
    return j(path).get("attempts",[]) if path.exists() else []
def natural(e):
    return sum(bool(x.get("ended")) for x in e)
def summary_cases(seq):
    return dict(n=len(seq),complete=sum(e["goal_met"] for e in seq),
                progress=sum(any(not k.startswith("★") for k in e["milestones"]) for e in seq),
                ineffective=sum(e.get("ineffective_repeated",e.get("pointless_total",0)) for e in seq),
                ticks=sum(e["survival_steps"] for e in seq),steps=sum(e["decisions"] for e in seq),
                logs=sum(e["collected"].get("log",0) for e in seq),ended=natural(seq),
                wall=sum(e["wall_s"] for e in seq))
def ranges(rows,fields):
    return {key:[min(v),median(v),max(v)] for key in fields if (v:=[r[key] for r in rows if key in r])}

mask=j(ROOT/"mask-decision.json")
ab=j(ROOT/"mask-ab/summary.json")["attempts"]
dagger=j(ROOT/"dagger/result.json")
ppo=j(ROOT/"ppo/result.json")
prior_metrics=j(ROOT/"pretraining-audit.json")
records=jl(ROOT/"ppo/metrics.jsonl")
policy=[r for r in records if not r.get("value_only")]
cur_episodes=jl(ROOT/"ppo/episodes.jsonl")
ppo["metric_ranges"]=ranges(policy,("pg_loss","vf_loss","bc_loss","bc_acc","bc_valid_frac","approx_kl","clip_frac","entropy","mean_score","bc_coef","grad_norm"))
ppo["updates"]=len(policy)
ppo["finite"]=all(math.isfinite(v) for r in ppo["metric_ranges"].values() for v in r)
ppo["episode_death_causes"]=Counter(e["death_cause"] for e in cur_episodes if e["died"])
ppo["episode_success"]=Counter(e["task"] for e in cur_episodes if e["success"])
rows=jl(ROOT/"ppo/real_labels.jsonl")
ppo["milestones_by_task"]={t:Counter(k for row in rows if row["task"]==t for k in row["milestones"]) for t in ppo["decision_tasks"]}
ppo["teacher_labels_by_task"]={t:Counter(row["label"] for row in rows if row["task"]==t and row["valid"]) for t in ppo["decision_tasks"]}
ppo["checkpoint_last_logged_steps"]=records[-1]["decision_steps"] if records else 0
ppo["plan"]=j(ROOT/"ppo/plan.json")
ppo["optim_steps"]=ppo["updates"]*4
new_ticks=sum(x["game_ticks"] for x in dagger["segments"])
dagger_stats=Counter()
for s in dagger["segments"]:
    for k in ("decisions","game_ticks","student_executed","teacher_executed","valid","natural_episodes",
              "student_disagreements","teacher_disagreements_executed","teacher_disagreements_with_effect"):
        dagger_stats[k]+=s.get(k,0)
dagger["totals"]=dagger_stats
dagger["milestone_cases"]={}
for x in dagger["segments"]:
    path=ROOT/"dagger"/f"{x['task']}-{x['seed']}.jsonl"
    entries=jl(path)
    dagger["milestone_cases"][path.stem]=[
        [e["index"]+1,e["student_executed"],e["executed"],e["milestones"]] for e in entries if e["milestones"]]
legacy_dagger_records={}
for path in sorted((OLD/"dagger").glob("*-[0-9]*.jsonl")):
    old_rows=jl(path)
    by_episode={}
    for e in old_rows:
        by_episode[e["episode"]]=int(e["ticks"])
    legacy_dagger_records[path.stem]=sum(by_episode.values())
old_dagger_ends=sum(s["complete_episodes"] for s in j(OLD/"dagger/result.json")["segments"])

dev=proc(ROOT/"dev/summary.json")
ind=proc(ROOT/"independent/summary.json")
devgroups={k:summary_cases([e for e in dev if e["candidate"]==k]) for k in sorted(set(e["candidate"] for e in dev))}
wall={k:int(v) for k,v in (row.split() for row in (ROOT/"real-wall.tsv").read_text().splitlines())}
python_wall=dict(mask_ab=j(ROOT/"mask-ab/summary.json")["runtime_s"],dagger=dagger["real_seconds"],
                 ppo=ppo["seconds"],dev=j(ROOT/"dev/summary.json")["wall_s"],
                 independent=j(ROOT/"independent/summary.json")["wall_s"])
selected=j(ROOT/"selection.json")
retention=j(ROOT/"retention.json")
sampling=jl(ROOT/"wsl-resource-samples.jsonl")
resource_active=[x for x in sampling if x["java"]]
starts=dict((k,len({(e["birth"]["x"],e["birth"]["y"],e["birth"]["z"]) for e in dev if e["seed"]==k}))
             for k in sorted(set(e["seed"] for e in dev)))
result=dict(mask=mask,ab=ab,dagger=dagger,ppo=ppo,development=dev,independent=ind,dev_starts=starts,
            dev_by_candidate=devgroups,ind_summary=summary_cases(ind),selected=selected,
            previous_ppo=prior_metrics["previous_ppo"],retention=retention,wall=wall,wall_sum=sum(wall.values()),
            python_wall=python_wall,python_wall_sum=round(sum(python_wall.values()),2),
            resources=dict(samples_java=len(resource_active),max_wsl_used=max(x["wsl_used_mib"] for x in resource_active),
                           max_java=max(x["java"] for x in sampling),median_wsl_cpu=median(x["cpu_pct"] for x in resource_active)),
            ledger=dict(dagger_before=448,dagger_new=dagger_stats["decisions"],dagger_total=448+dagger_stats["decisions"],
                        dagger_known_p31_ticks=sum(legacy_dagger_records.values()),dagger_current_ticks=new_ticks,
                        dagger_known_ends=old_dagger_ends+dagger_stats["natural_episodes"],
                        ppo_before=896,ppo_new=ppo["decisions"],ppo_total=896+ppo["decisions"],
                        ppo_previous_ticks=12352,ppo_ticks_total=12352+ppo["ticks"],
                        ppo_natural_total=8+ppo["natural_episodes"],nontraining_steps=sum(e["decisions"] for e in (*ab.values(),*dev,*ind)),
                        nontraining_ticks=sum(e["survival_steps"] for e in (*ab.values(),*dev,*ind)),
                        nontraining_ends=sum(bool(e.get("ended")) for e in (*ab.values(),*dev,*ind))))
(ROOT/"p32-evidence.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
print(json.dumps({k:v for k,v in result.items() if k in ("dev_by_candidate","ind_summary","selected","wall","resources","ledger")},ensure_ascii=False))
