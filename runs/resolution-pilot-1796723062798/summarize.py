import json, csv
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from mc_rl.models import load_checkpoint,to_tensors
from mc_rl.macros import MACROS

d=Path(__file__).parent
def read(name):
    return json.loads((d/name).read_text())
parts=[]
for seed in range(6301,6310):
    with np.load(d/f'{seed}.npz') as f:
        parts.append(dict(f))
data={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
episodes=[read(f'{s}.json') for s in range(6301,6310)]
print('teacher',sum(r['n'] for r in episodes),sum(r['ticks'] for r in episodes),sum(r['seconds'] for r in episodes),sum(r['reset'] for r in episodes))
print('milestones',[(r['seed'],r['episode']['milestones']) for r in episodes])
for size in (64,128):
    batch=dict(data)
    if size==64:
        batch['pov']=batch['pov'].reshape(-1,64,2,64,2,3).mean((2,4)).round().astype('uint8')
    x=to_tensors(batch,'cpu')
    results=[]
    for seed in (7,17,27):
        name=f'bc-{size}-{seed}'
        model,_=load_checkpoint(str(d/(name+'.pt')))
        model.eval()
        fit=read(name+'.json')
        valid=model.policy_mask(x).numpy()[np.arange(len(data['labels'])),data['labels']]
        train=valid & (data['groups']<=6306)
        val=valid & (data['groups']>6306)
        truth=data['labels'][val]
        inputs={k:v[val] for k,v in x.items()}
        def predict(obs):
            with torch.no_grad():
                return model(obs)[0].argmax(1).numpy()
        pred=predict(inputs)
        assert pred.tolist()==fit['history'][-1]['val']['predictions']
        rng=np.random.default_rng(91)
        shuffled=[]
        for repeat in range(10):
            perm=np.arange(len(pred))
            for s in (6307,6308,6309):
                ix=np.flatnonzero(data['groups'][val]==s)
                perm[ix]=rng.permutation(ix)
            shuffled.append(float(np.mean(predict(dict(inputs,pov=inputs['pov'][perm]))==truth)))
        final=fit['history'][-1]
        row=dict(seed=seed,train=final['train']['accuracy'],accuracy=final['val']['accuracy'],
                 recall=final['val']['recall'],loss=final['val']['loss'],shuffle=float(np.mean(shuffled)),
                 seconds=fit['seconds'],rss_mib=fit['rss_kib']/1024)
        results.append(row)
        print(size,seed,{k:round(v,4) for k,v in row.items()})
    (d/f'summary-{size}.json').write_text(json.dumps(results,indent=2))
    print('mean',size,{k:round(np.mean([r[k] for r in results]),4) for k in results[0]})
    print('map', {s:round(np.mean([read(f'bc-{size}-{seed}.json')['history'][-1]['val']['per_map'][str(s)] for seed in (7,17,27)]),3) for s in (6307,6308,6309)})
    print('classes', {name:(counts[1],round(np.mean([read(f'bc-{size}-{seed}.json')['history'][-1]['val']['classes'][name][0]/counts[1] for seed in (7,17,27)]),3)) for name,counts in final['val']['classes'].items()})
major=Counter(data['labels'][train]).most_common(1)[0][0]
print('n',train.sum(),val.sum(),'major',MACROS[major],float(np.mean(truth==major)))
print('train',Counter(MACROS[i] for i in data['labels'][train]))
