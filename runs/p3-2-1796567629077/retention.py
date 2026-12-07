from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from mc_rl.features import core_vector_size, task_of_vectors
from mc_rl.macros import MACROS
from mc_rl.models import load_checkpoint,to_tensors
from mc_rl.tasks import TASKS,TASK_INDEX,ALL_TASK_NAMES

ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/"p3-1-1796564562293"
OBS=("vec","pov","mask")
torch.set_num_threads(1)

def read_jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines()]

def load_cases(folder,match):
    result={}
    for path in sorted(folder.glob("*-[0-9]*.npz")):
        rows=read_jsonl(path.with_suffix(".jsonl"))
        ids=np.array([i for i,r in enumerate(rows) if match(r)],dtype=int)
        if not len(ids):
            continue
        with np.load(path) as d:
            result[path.stem]=({k:d[k][ids] for k in OBS},d["labels"][ids])
    return result

def evaluate(model,x,y):
    with torch.no_grad():
        of=[model(to_tensors({k:v[i:i+64] for k,v in x.items()},"cpu"))[0].softmax(-1).numpy()
              for i in range(0,len(y),64)]
    p=np.concatenate(of)
    argmax=p.argmax(1)
    return dict(n=len(y),agree=int((argmax==y).sum()),teacher_p=float(p[np.arange(len(y)),y].mean()),
                predicted=Counter(MACROS[i] for i in argmax),teacher_labels=Counter(MACROS[i] for i in y))

historical=load_cases(PREV/"dagger",lambda r:r["zero_level_state"] and r["teacher_legal"] and r["teacher"]!="look_level")
new=load_cases(ROOT/"dagger",lambda r:r["keep"] and r["student_executed"] and r["teacher"]!=r["student"])
weights={"initial_original":PREV/"dagger/bc.pt","initial":ROOT/"start-zero.pt","dagger":ROOT/"dagger/bc.pt"}
if not json.loads((ROOT/"mask-decision.json").read_text())["adopt"]:
    weights["initial"]=weights["initial_original"]
for p in sorted((ROOT/"ppo/checkpoints").glob("*.pt")):
    weights[p.stem]=p
result={}
actor_ref,_=load_checkpoint(weights["dagger"],"cpu")
actor_ref={k:v.detach().clone() for k,v in actor_ref.pi.state_dict().items()}
for role,weight in weights.items():
    model,_=load_checkpoint(weight,"cpu")
    model.eval()
    old_result={k:evaluate(model,*v) for k,v in historical.items()}
    new_result={k:evaluate(model,*v) for k,v in new.items()}
    new_task=defaultdict(list)
    for key,row in new_result.items():
        new_task[key.split("-")[0]].append(row["teacher_p"])
    old_dig=old_result.get("shelter-1823",{})
    avg_by_task={k:mean(l) for k,l in new_task.items()}
    combined=mean([old_dig["teacher_p"],*avg_by_task.values()]) if old_dig else mean(avg_by_task.values())
    head_l2=sum((v-actor_ref[k]).square().sum().item() for k,v in model.pi.state_dict().items())**.5
    result[role]=dict(weight=str(weight.relative_to(ROOT.parent.parent)),historic=old_result,p32=new_result,actor_head_l2_vs_dagger=head_l2,
                      new_task_mean=avg_by_task,retention=combined,historic_shelter_p=old_dig.get("teacher_p"))

ppo_roles=[k for k in weights if k.startswith("step-") and int(k.split("-")[1])>=384]
if ppo_roles:
    choice=max(ppo_roles,key=lambda k:(result[k]["retention"],-int(k.split("-")[1])))
    weights["ppo"]=weights[choice]
else:
    choice=None

with np.load(ROOT/"dagger"/"aggregated.npz") as d:
    task_ids=task_of_vectors(d["vec"])
    conditioning=dict(dataset_task_counts=Counter(ALL_TASK_NAMES[i] for i in task_ids),source_row_counterfactual={})
    actual=TASK_INDEX["survive_day"]
    core=core_vector_size()
    one_hot_start=core-len(TASKS)
    for skill in ("wood","craft","shelter"):
        picked=np.flatnonzero(task_ids==TASK_INDEX[skill])[:120]
        if not len(picked):
            continue
        x={k:d[k][picked] for k in OBS}
        changed={**x,"vec":x["vec"].copy()}
        changed["vec"][:,one_hot_start:core]=0
        changed["vec"][:,one_hot_start+actual]=1
        assert np.all(task_of_vectors(changed["vec"])==actual)
        q={}
        for role in ["initial","dagger"]+(["ppo"] if choice else []):
            model,_=load_checkpoint(weights[role],"cpu")
            model.eval()
            with torch.no_grad():
                a=model(to_tensors(x,"cpu"))[0].softmax(-1)
                b=model(to_tensors(changed,"cpu"))[0].softmax(-1)
            q[role]=dict(n=len(a),changed_top1=int((a.argmax(1)!=b.argmax(1)).sum()),
                mean_tv=float(.5*(a-b).abs().sum(1).mean()),
                native=Counter(MACROS[i] for i in a.argmax(1).tolist()),
                survive_day_code=Counter(MACROS[i] for i in b.argmax(1).tolist()))
        conditioning["source_row_counterfactual"][skill]=q
evidence=dict(models=result,ppo_candidate=choice,scheme="Mean of old shelter teacher probability and "
              "new correction probabilities averaged by map then by task; ties to earlier snapshot. "
              "Used only for shortlist before live development.",conditioning=conditioning,
              weights={k:str(v.relative_to(ROOT.parent.parent)) for k,v in weights.items() if k in {"initial","dagger","ppo"}})
(ROOT/"retention.json").write_text(json.dumps(evidence,indent=2)+"\n")
print("RETENTION",json.dumps({k:[r["retention"],r["historic_shelter_p"]] for k,r in result.items()}),
      "PPO",choice,flush=True)
