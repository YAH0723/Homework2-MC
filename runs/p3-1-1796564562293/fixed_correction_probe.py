"""Inspect all frozen policies on the same real corrective observations."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from mc_rl.models import load_checkpoint,to_tensors
from mc_rl.macros import MACROS,MACRO_INDEX

root=Path(__file__).resolve().parent
p3=root.parent/"p3-0-1796561944836"
weights={"old-bc":p3/"bc-targeted-full.pt","new-bc":root/"new-bc/bc.pt",
         "dagger":root/"dagger/bc.pt","ppo":root/"ppo/last.pt"}
torch.set_num_threads(1)
groups={}
for path in sorted((root/"dagger").glob("*-[0-9]*.npz")):
    rows=[json.loads(x) for x in path.with_suffix(".jsonl").read_text().splitlines()]
    use=np.array([i for i,x in enumerate(rows) if x["zero_level_state"] and x["teacher_legal"]
                  and x["teacher"]!="look_level"],dtype=np.int64)
    if not len(use):
        continue
    with np.load(path) as data:
        groups[path.stem]=({k:data[k][use] for k in ("vec","pov","mask")},data["labels"][use])
result={}
for role,checkpoint in weights.items():
    model,_=load_checkpoint(checkpoint,"cpu")
    model.eval()
    result[role]={}
    for name,(x,y) in groups.items():
        with torch.no_grad():
            logits,_=model(to_tensors(x,"cpu"))
        probs=logits.softmax(-1).numpy()
        pred=probs.argmax(axis=1)
        result[role][name]=dict(n=len(y),correct=int(np.sum(pred==y)),
            teacher_prob=float(probs[np.arange(len(y)),y].mean()),
            look_level=int(np.sum(pred==MACRO_INDEX["look_level"])),
            teacher_hist=Counter(MACROS[i] for i in y),
            predicted=Counter(MACROS[i] for i in pred))
(root/"correction-checkpoints.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
print(json.dumps(result,ensure_ascii=False))

