from freeze import *
from features13 import *
from torch import nn
import torch,collections
torch.set_num_threads(1)
check()
assert sha(here/'data.npz')==read(here/'data.json')['sha']
data=np.load(here/'data.npz')
results={}; weights={}
for k,act in ACT.items():
    train=data['train'+k]; x=train[:,3:];y=torch.tensor(train[:,2],dtype=torch.long)
    if k=='site':
        flipped=x.copy();flipped[:,0]*=-1;flipped[:,2:6]=x[:,[3,2,5,4]]
        ix=np.abs(x[:,0])>.27
        x=np.concatenate((x,flipped[ix]))
        y=torch.cat((y,torch.tensor([0,1,3,2,5,4,6])[y[ix]]))
    mean=x.mean(0);sd=np.maximum(x.std(0),.055)
    z=torch.from_numpy(np.clip((x-mean)/sd,-5,5))
    freq=torch.bincount(y,minlength=len(act)).float()
    lossfn=nn.CrossEntropyLoss(weight=((len(x)/freq.clamp_min(3))**.38))
    ws=[]
    for seed in (1301,1302,1303):
        torch.manual_seed(seed)
        m=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Dropout(.10),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,len(act)))
        opt=torch.optim.AdamW(m.parameters(),lr=.006,weight_decay=.01)
        lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,95)
        for epoch in range(95):
            for ix in torch.randperm(len(z)).split(96):
                loss=lossfn(m(z[ix]),y[ix]);opt.zero_grad();loss.backward();opt.step()
            lr.step()
        ws.append([t.detach().numpy().T if t.ndim==2 else t.detach().numpy()[None] for t in m.parameters()])
    weights[k+'mean']=mean;weights[k+'sd']=sd
    for i,params in enumerate(zip(*ws)):weights[k+str(i)]=np.stack(params)
    print('trained',k,len(x),flush=True)
np.savez(here/'skills13.npz',**weights)
model=Ensemble(here/'skills13.npz')
for k,act in ACT.items():
    val=data['val'+k];labels=[act[int(i)] for i in val[:,2]]
    pred,probs=zip(*(model.predict(k,r[3:]) for r in val))
    taken=np.array(probs)>=TH[k];ok=np.array(pred)==labels
    counts={}
    for a in act:
        mask=np.array(labels)==a
        counts[a]=[int(mask.sum()),int((mask&ok).sum()),int((mask&taken).sum()),int((mask&taken&ok).sum())]
    d=dict(train=len(data['train'+k]),val=len(val),worlds=len(set(val[:,0])),correct=int(ok.sum()),accepted=int(taken.sum()),hit=int((ok&taken).sum()),threshold=TH[k],majority=collections.Counter(labels).most_common(1)[0])
    print(k,d,flush=True)
    results[k]=dict(**d,per_action=counts)
save(here/'offline.json',dict(results=results,sha=sha(here/'skills13.npz'),dataset=sha(here/'data.npz')))
