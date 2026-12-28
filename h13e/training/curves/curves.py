"""Read only the frozen models and teacher arrays. No MineRL or change to the published weights."""
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
p=root.parents[1]; h=p.parent/'V8-H12'
sys.path[:0]=[str(h),str(p)]
from train12 import dataset,Forest,read
from features13 import ACT
from wall12e import Wall
out=root/'curves';out.mkdir(exist_ok=True)
def write(path,header,rows):
 with (out/path).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(rows)
def metrics(P,y):
 return [float(-np.log(np.maximum(P[np.arange(len(y)),y],1e-15)).mean()),float((np.argmax(P,axis=1)==y).mean())]
def high():
 model=Forest(h/'tasks.npz')
 def stream(split):
  data=dataset(split)
  if split=='val':
   allhits=0
   for d in data:
    a=Wall(h/'wall_e.npy',model)(d['z'])
    allhits+=int(((a.argmax(1)==d['y'])&d['dense']).sum())
   assert allhits==read(h/'offline_e.json')['val']['correct']
  x,y=[np.concatenate([d[key][d['dense']] for d in data]) for key in ('z','y')]
  print('features',split,x.shape,flush=True)
  tr=model.trees;val=[]
  for i in range(0,len(x),256):
   a=x[i:i+256];pos=np.zeros((len(a),len(tr)),np.int32)
   for _ in range(6):
    ix=tr,pos
    pos=np.where(a[np.arange(len(a))[:,None],model.cols[ix]]<=model.th[ix],model.l[ix],model.r[ix])
   val.append(model.val[tr,pos].reshape(len(a),95,10))
  val=np.concatenate(val)
  scores=np.zeros((len(y),10));m=[]
  for j in range(95):
   scores+=val[:,j,:]
   e=np.exp(scores-scores.max(1,keepdims=True))
   m.append(metrics(e/e.sum(1,keepdims=True),y))
  if split=='val':assert m[-1][1]==read(h/'offline.json')['val']['accuracy']
  return m
 a=stream('train');b=stream('val')
 write('planner.csv',['round','train_ce','train_accuracy','val_ce','val_accuracy'],[[i+1,*u,*v] for i,(u,v) in enumerate(zip(a,b))])
 print('final',a[-1],b[-1],flush=True)
def low():
 import torch
 from torch import nn
 torch.set_num_threads(1)
 data=np.load(p/'data.npz');ref=np.load(p/'skills13.npz')
 assert hashlib.sha256((p/'data.npz').read_bytes()).hexdigest()==read(p/'offline.json')['dataset']
 rows=[];errs={}
 for k,act in ACT.items():
  train=data['train'+k];x=train[:,3:];y=torch.tensor(train[:,2],dtype=torch.long)
  if k=='site':
   f=x.copy();f[:,0]*=-1;f[:,2:6]=x[:,[3,2,5,4]]
   ix=np.abs(x[:,0])>.27
   x=np.concatenate([x,f[ix]]);y=torch.cat((y,torch.tensor([0,1,3,2,5,4,6])[y[ix]]))
  mean=x.mean(0);sd=np.maximum(x.std(0),.055)
  assert np.array_equal(mean,ref[k+'mean']) and np.array_equal(sd,ref[k+'sd'])
  val=data['val'+k];vy=val[:,2].astype(int)
  def zscore(x):return torch.from_numpy(np.clip((x-mean)/sd,-5,5))
  z,v=zscore(x),zscore(val[:,3:])
  freq=torch.bincount(y,minlength=len(act)).float()
  lossfn=nn.CrossEntropyLoss(weight=((len(x)/freq.clamp_min(3))**.38))
  preds=[]
  for i,seed in enumerate((1301,1302,1303)):
   torch.manual_seed(seed)
   m=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Dropout(.10),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,len(act)))
   opt=torch.optim.AdamW(m.parameters(),lr=.006,weight_decay=.01)
   lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,95);history=[]
   for epoch in range(95):
    for idx in torch.randperm(len(z)).split(96):
     loss=lossfn(m(z[idx]),y[idx]);opt.zero_grad();loss.backward();opt.step()
    lr.step()
    m.eval()
    with torch.no_grad():history.append(m(torch.cat((z,v))).softmax(1).numpy())
    m.train()
   preds.append(history)
   arr=[t.detach().numpy().T if t.ndim==2 else t.detach().numpy()[None] for t in m.parameters()]
   errs[k+str(seed)]=max(float(np.max(np.abs(a-ref[k+str(j)][i]))) for j,a in enumerate(arr))
  for epoch,prob in enumerate(np.mean(preds,axis=0),1):
   rows.append([k,epoch,*metrics(prob[:len(z)],y.numpy()),*metrics(prob[len(z):],vy)])
  print(k,rows[-1],errs,flush=True)
 write('skills.csv',['head','epoch','train_ce','train_accuracy','val_ce','val_accuracy'],rows)
 (out/'reproduction.json').write_text(json.dumps(dict(torch=str(torch.__version__),numpy=np.__version__,max_abs_weight_delta=errs),indent=2))
if __name__=='__main__':
 low()
 high()
