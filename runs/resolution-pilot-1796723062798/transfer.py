from pathlib import Path
import sys
import numpy as np
import torch
from mc_rl.models import load_checkpoint, save_checkpoint, to_tensors
from mc_rl.imitation import bc_step
import json, time

d = Path(__file__).parent
size = int(sys.argv[1])
parts = []
for seed in range(6301,6310):
    with np.load(d/f'{seed}.npz') as f:
        parts.append(dict(f))
data = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
if size == 64:
    data['pov'] = data['pov'].reshape(-1,64,2,64,2,3).mean((2,4)).round().astype('uint8')
x = to_tensors(data,'cpu')
y = torch.as_tensor(data['labels'],dtype=torch.long)
tr = np.flatnonzero(data['groups']<=6306)
va = np.flatnonzero(data['groups']>6306)
def score(model):
    with torch.no_grad():
        logits=torch.cat([model({k:v[b] for k,v in x.items()})[0] for b in np.array_split(va,5)])
        pred=logits.argmax(1)
        hit=(pred==y[va]).float()
        return dict(acc=float(hit.mean()),recall=float(torch.stack([hit[y[va]==c].mean() for c in y[va].unique()]).mean()),
                    loss=float(torch.nn.functional.cross_entropy(logits,y[va])),pred=pred.tolist())
for seed in (7,17,27):
    rng=np.random.default_rng(seed)
    model,_=load_checkpoint('runs/p3-4-1796629944324/ppo/checkpoints/step-2048.pt')
    model.pov_size=size
    assert model.policy_mask(x).gather(1,y[:,None]).all()
    weights=torch.bincount(y[tr],minlength=model.num_actions).clamp_min(1).float().rsqrt()
    opt=torch.optim.Adam(model.parameters(),lr=0.00003)
    history={0:score(model)}
    model.train()
    for step in range(1,101):
        b=rng.choice(tr,32,replace=True)
        loss=bc_step(model,opt,{k:v[b] for k,v in x.items()},y[b],weights)
        assert np.isfinite(loss)
        if step in (25,50,100):
            history[step]=score(model)
    name=f'transfer-{size}-{seed}'
    save_checkpoint(str(d/(name+'.pt')),model,dict(task='craft',steps=100))
    (d/(name+'.json')).write_text(json.dumps(history))
    print(name,[(step,round(s['acc'],3),round(s['recall'],3)) for step,s in history.items()])
