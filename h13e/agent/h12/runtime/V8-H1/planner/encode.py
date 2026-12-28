"""Frozen, observation-only feature encoder. Operates identically online and offline."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
DATA=HERE.parent
TEACHER=DATA/'teacher'
sys.path[:0]=[str(TEACHER),str(TEACHER/'runtime')]
from mc_rl.models import load_checkpoint
import trees,vision3
from ore import Ore
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,obj):
    tmp=p.with_suffix('.writing')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(p)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pov=load_checkpoint(str(TEACHER/'round3.pt'),'cpu')[0].pov
        self.tree=trees.load()
        self.animal=vision3.net()
        self.ore=Ore()
        for net,k in [(self.animal,'sight3.pt'),(self.ore,'ore.pt')]:
            net.load_state_dict(torch.load(TEACHER/k,map_location='cpu',weights_only=True))
        self.requires_grad_(False).eval()

    @torch.inference_mode()
    def forward(self,pov,vec,mask):
        assert pov.shape[1:]==(128,128,3) and vec.size(1)==245 and mask.size(1)==33
        img=pov.permute(0,3,1,2).float()/255
        both=self.animal(torch.cat([img,img.flip(3)]))
        a,b=both.chunk(2)
        animal=(a+b.flip(3))*.5
        tree=self.tree(img)
        # Evaluate detectors uniformly even when DAPG24 would never call them.
        heat=torch.cat([animal[:,:1].sigmoid(),tree[:,:3].softmax(1)[:,1:]],1)
        ranges=torch.cat([animal[:,1:],tree[:,3:],tree[:,3:]],1).clamp(-1,3)
        peak,idx=heat[:,:,3:28,2:30].flatten(2).max(2)
        x,y=idx%28+2,idx//28+3
        distance=ranges.flatten(2).gather(2,(y*32+x).unsqueeze(2)).squeeze(2)
        spatial=F.adaptive_max_pool2d(heat[:,:,3:28,2:30],(3,3)).flatten(1)
        loc=torch.cat([peak,peak*(x-16)/16,peak*(y-16)/16,peak*distance/3],1)
        patches=torch.stack([pov[:,y-8:y+8,x-8:x+8] for y in (40,64,88) for x in (40,64,88)],1)
        stone=self.ore(patches.flatten(0,1)).softmax(1)[:,1:].reshape(len(img),-1)
        color=F.adaptive_avg_pool2d(img,(3,3)).flatten(1)
        visual=torch.cat([spatial,loc,stone,color],1)
        # The task is constant survive_day. Do not expose teacher phases or post-decision masks.
        return torch.cat([vec,mask.float(),visual,self.pov(pov)],1)

def cache(j,encoder):
    uid=j['uid'];p=DATA/j['split']/uid
    q=HERE/'cache'
    q.mkdir(exist_ok=True)
    dst=q/(uid+'.npz')
    key=sha(HERE/'encode.py')+sha(p/'result.json')
    if dst.exists():
        with np.load(dst,allow_pickle=False) as z:
            if str(z['key'])==key:return dst
    summary=read(p/'audit.json')
    meta=read(p/'result.json')
    assert summary['seed']==j['seed'] and meta['uid']==uid
    assert meta['teacher_sha']==sha(DATA/'teacher.json') and meta['main_policy'] and not meta['privileged']
    assert sha(p/'public.npz')==meta['hashes']['public.npz']
    with np.load(p/'public.npz',allow_pickle=False) as f:
        rgb,vec,mask=f['pov'][:-1],f['vec'],f['mask']
    n=len(vec)
    assert len(rgb)==n==len(mask)==summary['decisions']
    def encode(a,b):
        return encoder(*[torch.from_numpy(v[a:b]) for v in (rgb,vec,mask)]).cpu()
    features=torch.cat([encode(i,i+12) for i in range(0,n,12)])
    assert features.shape==(n,618) and features.isfinite().all()
    # Check batch independence with a singleton, including the first frame of every world.
    assert torch.allclose(encode(0,1),features[:1],atol=1e-4,rtol=1e-4)
    tmp=dst.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez(f,key=key,x=features.numpy())
    tmp.replace(dst)
    print('CACHED',uid,n,flush=True)
    return dst

if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    e=Encoder()
    for j in read(DATA/'train.json'):cache(j,e)
