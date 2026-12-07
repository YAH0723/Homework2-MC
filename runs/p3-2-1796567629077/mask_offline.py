import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from mc_rl.macros import MACROS
from mc_rl.models import LOOK_LEVEL_INDEX, PITCH_INDEX, load_checkpoint, to_tensors

ROOT=Path(__file__).resolve().parent
prior=ROOT.parent/"p3-1-1796564562293"
torch.set_num_threads(1)
model,_=load_checkpoint(prior/"dagger/bc.pt","cpu")
materials=[]
for file in sorted((prior/"dagger").glob("*-[0-9]*.npz")):
    with np.load(file) as data:
        materials.append({key:data[key] for key in ("vec","pov","mask","labels")})
data={k:np.concatenate([row[k] for row in materials]) for k in materials[0]}
obs=to_tensors({k:data[k] for k in ("vec","pov","mask")},"cpu")
horizontal=data["vec"][:,PITCH_INDEX]==0
weights={}
for name in ("original","zero"):
    model.zero_level_mask=(name=="zero")
    with torch.no_grad():
        logits,_=model(obs)
    prob=logits.softmax(-1).numpy()
    argmax=prob.argmax(1)
    weights[name]=dict(horizon_zero=len(data["vec"][horizontal]),det_zero_look=int(np.sum(argmax[horizontal]==LOOK_LEVEL_INDEX)),
                       expected_sample_zero_look=float(prob[horizontal,LOOK_LEVEL_INDEX].sum()),
                       expected_sample_action_change=float((1-prob.max(1)).sum()),
                       argmax_at_zero=Counter(MACROS[i] for i in argmax[horizontal]),
                       original_label_compatibility=int(np.count_nonzero(model.policy_mask(obs).numpy()[
                           np.arange(len(argmax)),np.maximum(data["labels"],0)] & (data["labels"]>=0))))
    if name=="original":
        baseline=argmax
    else:
        replaced=horizontal&(baseline==LOOK_LEVEL_INDEX)
        weights["replacements"]=Counter(MACROS[i] for i in argmax[replaced])
report=dict(rows=len(data["vec"]),pitch_zero_count=int(horizontal.sum()),methods=weights)
(ROOT/"mask-offline.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report),flush=True)

