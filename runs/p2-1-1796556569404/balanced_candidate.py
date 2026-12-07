from pathlib import Path
from collections import Counter
from time import perf_counter
import csv
import importlib.util
import json

import numpy as np
import torch

from mc_rl.imitation import bc_step
from mc_rl.macros import MACROS, NUM_MACROS
from mc_rl.models import save_checkpoint, to_tensors
from offline_bc import new_model, score, ROOT, P2, OBS

manifest=json.loads((P2/"p2-dataset.json").read_text())
spec=importlib.util.spec_from_file_location("p2_assembly_for_candidate",P2/"p2_bc.py")
original=importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
batches=[original.filter_oscillating_pairs(P2/row["path"],row.get("witness_steps"))[0] for row in manifest["included"]]
data={k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
train=np.flatnonzero(data["groups"]%20!=1)
val=np.flatnonzero(data["groups"]%20==1)
assert len(train)==763 and len(val)==20
y=data["labels"]
classes=np.unique(y[train])
pools={i:train[y[train]==i] for i in classes}
rng=np.random.default_rng(23)
model=new_model()
optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
w=torch.ones(NUM_MACROS)
start=perf_counter()
exposures=Counter()
metrics=[]
for step in range(1,73):
    model.train()
    selected=np.resize(rng.permutation(classes),64)
    idx=np.array([rng.choice(pools[i]) for i in selected])
    exposures.update(MACROS[i] for i in selected)
    loss=bc_step(model,optimizer,to_tensors({k:data[k][idx] for k in OBS},"cpu"),
                 torch.from_numpy(y[idx]),w)
    if step in (1,12,24,48,72):
        metrics.append({"updates":step,"loss":loss,"train":score(model,{k:v[train] for k,v in data.items()}),
                        "old_narrow_window":score(model,{k:v[val] for k,v in data.items()})})
final=metrics[-1]
print("FIXED_UPDATES", final["updates"], "TRAIN", final["train"]["acc"], final["train"]["class_mean_recall"],
      final["train"]["predicted"], "NARROW", final["old_narrow_window"]["acc"],
      final["old_narrow_window"]["predicted"],flush=True)
save_checkpoint(ROOT/"bc_balanced_candidate.pt",model,{"purpose":"diagnostic candidate", "updates":72,
                 "data":"P2 filtered 763 training rows, class-stratified resampling", "candidate_only":True})
(ROOT/"candidate-offline.json").write_text(json.dumps({"seconds":round(perf_counter()-start,3),
    "checkpoint_selection":"fixed 72 optimizer updates; narrow held-out 20 rows not used for selection",
    "optimizer_exposures":dict(exposures),"snapshots":metrics},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
funnel=json.loads((ROOT/"data-funnel.json").read_text())
with (ROOT/"action-funnel.csv").open("w",newline="",encoding="utf-8") as f:
    csvout=csv.writer(f)
    reasons=list(funnel["removed"])
    csvout.writerow(["action","raw_count","retained_count","train_count","train_fraction_pct","val_count",
                     "val_fraction_pct","train_class_weight",*reasons])
    for action in MACROS:
        c=[funnel[s]["actions"][action] for s in ("raw","used","train","val")]
        csvout.writerow([action,c[0]["n"],c[1]["n"],c[2]["n"],c[2]["percent"],c[3]["n"],c[3]["percent"],
                         funnel["train_weight"][action],*[funnel["removed"][r]["actions"][action]["n"] for r in reasons]])

