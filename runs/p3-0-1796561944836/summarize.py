import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text())

def readlog(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]

phases={}
teachers={}
student={}
for file in sorted(ROOT.glob("*/summary.json")):
    rounds=read(file)
    stage=file.parent.name
    trials=rounds["attempts"]
    if isinstance(trials,dict):
        items=list(trials.items())
    else:
        items=[(f"{row['task']}-{row['seed']}",row) for row in trials]
    phases[stage]=dict(seconds=rounds["runtime_s"],attempts=len(items),decisions=sum(row["decisions"] for _,row in items),
                       labels=sum(row.get("saved_teacher_labels",0) for _,row in items),
                       rss=max((row["peak_tree_rss_mib"] for _,row in items),default=0),
                       rates=[row["decisions_per_s"] for _,row in items])
    for tag,row in items:
        compact={k:row[k] for k in ("task","seed","decisions","score","goal_met","actions","milestones","wall_s")}
        compact.update(survival_steps=row["survival_steps"],died=row["died"], invalid=row["invalid"])
        if row["role"]=="teacher":
            trace=readlog(file.parent/tag/"trace.jsonl")
            source=compact["source"]=stage
            compact.update(saved=row.get("saved_teacher_labels",0),repicked_table=row.get("repicked_table",False),
                           scripted=sum(x.get("source")=="scripted_state_setup" for x in trace),
                           first_meat=next(([x["decision"],x["tick"]] for x in trace if "meat1" in x["newly"]),None),
                           first_eat=next(([x["decision"],x["tick"],x["before"]["meat"],x["after"]["meat"],
                                           x["before"]["food"],x["after"]["food"]]
                                           for x in trace if "ate" in x["newly"]),None))
            teachers[f"{stage}/{tag}"]=compact
        else:
            compact["path"]=f"{stage}/{tag}"
            student[f"{stage}/{tag}"]=compact
train={name:x for name,x in teachers.items() if name.startswith("train-")}
dev={name:x for name,x in teachers.items() if name.startswith("dev-")}
result=dict(phases=phases,train=train,dev=dev,student=student)
if (ROOT/"data-audit.json").exists():
    result["dataset"]=read(ROOT/"data-audit.json")
if (ROOT/"bc-comparison.json").exists():
    raw=read(ROOT/"bc-comparison.json")
    result["bc"]={}
    result["bc_winner"]=raw["best_variant"]
    result["bc_comparator"]=raw["comparator"]
    result["offline_training_time_s"]=raw["offline_wall_s"]
    for label,value in raw["results"].items():
        best=value["best"]
        val=best["validation"]
        result["bc"][label]=dict(size=value["unique_n"],update=best["update"],train_loss=best["mean_train_loss_last_40"],
                                 score=val["selection_score"],recall=val["mean_recall"],acc=val["accuracy"],
                                 val_n=val["n"],predicted=val["predicted"],
                                 by_skill={s:{"hits":m["correct"],"n":m["n"],"direct_hits":m["direct"]["correct"],
                                              "direct_n":m["direct"]["n"]} for s,m in val["by_skill"].items()})
if (ROOT/"locked-gate.json").exists():
    result["gate"]=read(ROOT/"locked-gate.json")
mixed={}
if (ROOT/"mixed-wall.tsv").exists():
    mixed={x[0]:float(x[1]) for x in (line.split() for line in (ROOT/"mixed-wall.tsv").read_text().splitlines()) if x}
if (ROOT/"dagger/result.json").exists():
    d=read(ROOT/"dagger/result.json")
    result["dagger"]=dict(decisions=d["decisions"],runtime_s=d["runtime_s"],original_rows=d["original_rows"],
                          combined_rows=d["combined_rows"],segments=d["segments"],
                          before=d["validation_before"]["selection_score"],
                          after=d["best"]["validation"]["selection_score"])
if (ROOT/"ppo/metrics.jsonl").exists():
    metrics=readlog(ROOT/"ppo/metrics.jsonl")
    if metrics:
        last=metrics[-1]
        policy=[row for row in metrics if row["value_only"]==0]
        result["ppo"]=dict(last=last,policy_updates=len(policy),value_only=len(metrics)-len(policy),
                           imitation_checks=[{k:v for k,v in row.items()
                                              if k in ("update","bc_acc","bc_loss","bc_valid_frac","teacher_valid_frac",
                                                       "approx_kl","grad_norm")} for row in policy])
result["real_seconds"]=round(sum(x["seconds"] for x in phases.values())+sum(mixed.values()),2)
result["real_decisions"]=sum(x["decisions"] for x in phases.values())+result.get("dagger",{}).get("decisions",0)+result.get("ppo",{}).get("last",{}).get("decision_steps",0)
result["rss_peak_mib"]=max((x["rss"] for x in phases.values()),default=0)
result["teacher_raw_labels"]=sum(x["saved"] for x in train.values())
result["teacher_dev_labels"]=sum(x["saved"] for x in dev.values())
rates=[r for x in phases.values() for r in x["rates"]]
result["trial_median_decisions_per_s"]=median(rates) if rates else None
(ROOT/"p3-evidence.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
for name,stage in phases.items():
    print("PHASE",name,stage["seconds"],stage["decisions"],stage["labels"])
for key in ("bc","gate","dagger","ppo"):
    if key in result:
        if key=="gate":
            print(key,result[key]["open_mixed"],result[key]["repeated_skills"],result[key]["qualifying_worlds"])
        else:
            print(key,result[key])
print("TOTAL",result["real_seconds"],result["real_decisions"],result["rss_peak_mib"])

