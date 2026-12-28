"""Portable H2 inference. Calls neither a teacher policy nor LightGBM."""
from signals import *
from cues import Sensors
from encode import Encoder
from net import Planner
from context_features import Context
from temporal import temporal
from forest_array import Forest
from fusion import blend
from collections import deque
import torch

def load_h1():
    checkpoint=P/'final/H1.pt'
    assert sha(checkpoint)==read(P/'final/freeze.json')['checkpoint']
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=Planner(ck['config']['kind'])
    model.load_state_dict(ck['params'])
    return model.eval()

class Scheduler:
    """Pass one standard student observation per macro with the player's own x,y,z."""
    def __init__(self,folder=ROOT/'final'):
        self.lock=read(folder/'freeze.json')
        for k,d in self.lock['files'].items():assert sha(ROOT/k)==d,k
        self.h1=load_h1()
        self.encoder=Encoder()
        self.sensors=Sensors(self.encoder.animal,self.encoder.ore)
        self.models={k:Forest(folder/(k+'.npz')) for k in ('skill','destination','change')}
        self.settings=self.lock['settings']
        self.reset()
    def reset(self):
        self.h=None;self.context=Context();self.last=None
        self.history=deque(maxlen=130)
    def from_features(self,x,r,v,pos):
        self.history.append((x,r,v,pos))
        a,b,c,d=[np.asarray(t) for t in zip(*self.history)]
        new_x=np.column_stack((features(a,b)[-1:],temporal(a,d.astype('d'),c)[-1:]))
        tree={k:m(new_x) for k,m in self.models.items()}
        h1,hc,self.h=self.h1.step(self.context.update(torch.from_numpy(x)),self.h)
        tree['h1']=h1.numpy()[None];tree['h1_change']=np.array([hc.item()])
        tree['variation']=np.array([0. if self.last is None else np.abs(tree['skill']-self.last).sum()/2])
        self.last=tree['skill']
        p,s=blend(tree,self.settings)
        return p[0],float(s[0])
    @torch.inference_mode()
    def observe(self,pov,vec,mask,xyz):
        rgb=np.ascontiguousarray(pov)[None]
        x=self.encoder(torch.from_numpy(rgb),torch.from_numpy(np.asarray(vec,dtype='f')[None]),
                       torch.from_numpy(np.asarray(mask,dtype=bool)[None])).numpy()[0]
        v=self.sensors.scan(rgb,[float(vec[8])*90])[0]
        p,s=self.from_features(x,texture(rgb)[0],v,np.asarray(xyz,dtype=np.float64))
        return dict(skill=NAMES[int(p.argmax())],score=float(p.max()),change_score=s,
                    change=bool(s>self.settings['th']),distribution=p.tolist())
