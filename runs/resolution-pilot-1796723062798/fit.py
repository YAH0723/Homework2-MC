import json, time, resource, sys
from pathlib import Path
import numpy as np
import torch
from mc_rl.models import ActorCritic, save_checkpoint, to_tensors
from mc_rl.imitation import bc_step
from mc_rl.macros import MACROS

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
groups = data['groups']
train = np.flatnonzero(groups<=6306)
valid = np.flatnonzero(groups>6306)
counts = torch.bincount(y[train],minlength=len(MACROS))
weights = counts.clamp_min(1).float().rsqrt()

def score(model, idx):
    with torch.no_grad():
        logits = torch.cat([model({k:v[b] for k,v in x.items()})[0] for b in np.array_split(idx,1+len(idx)//32)])
        loss = torch.nn.functional.cross_entropy(logits,y[idx])
        pred = logits.argmax(1)
        correct = pred == y[idx]
        classes = {MACROS[c]:[int(correct[y[idx]==c].sum()),int((y[idx]==c).sum())] for c in y[idx].unique()}
        return dict(accuracy=float(correct.float().mean()),loss=float(loss),
                    recall=float(np.mean([n/m for n,m in classes.values()])),classes=classes,
                    per_map={str(s):float(correct[groups[idx]==s].float().mean()) for s in np.unique(groups[idx])},
                    predictions=pred.tolist())

for seed in (7,17,27):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ActorCritic(x['vec'].shape[1],len(MACROS),pov_size=size,zero_level_mask=True)
    legal = model.policy_mask(x).gather(1,y[:,None]).squeeze().numpy()
    tr, va = train[legal[train]],valid[legal[valid]]
    weights = torch.bincount(y[tr],minlength=len(MACROS)).clamp_min(1).float().rsqrt()
    opt = torch.optim.Adam(model.parameters(),lr=0.0003)
    history = []
    losses = []
    seconds = 0
    for step in range(1,101):
        batch = rng.choice(tr,32,replace=True)
        start = time.perf_counter()
        losses.append(bc_step(model,opt,{k:v[batch] for k,v in x.items()},y[batch],weights))
        seconds += time.perf_counter()-start
        if step in (25,50,100):
            history.append(dict(step=step,train=score(model,tr),val=score(model,va)))
    assert np.isfinite(losses).all()
    result = dict(size=size,seed=seed,n_train=len(tr),n_val=len(va),excluded=int((~legal).sum()),
                  seconds=seconds,rss_kib=resource.getrusage(0).ru_maxrss,losses=losses,history=history)
    name = f'bc-{size}-{seed}'
    save_checkpoint(str(d/(name+'.pt')),model,dict(task='craft',steps=100))
    (d/(name+'.json')).write_text(json.dumps(result))
    print(name, len(tr),len(va),round(seconds,2),[(round(h['train']['accuracy'],3),round(h['val']['accuracy'],3),round(h['val']['recall'],3)) for h in history])
