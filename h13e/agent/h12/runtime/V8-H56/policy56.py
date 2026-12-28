"""Post-tool scheduler. Inputs are causal public features and frozen H2 outputs."""
from common import *
import torch.nn as nn
from collections import deque
ACTIVE=(0,3,4,5,6)
IDX=np.array(ACTIVE)
def inputs(x,v,pos,p,b):
    n=len(x);i=np.arange(n);t=np.rint(x[:,11]*24000)
    def prev(y,k=1):return y[np.maximum(0,i-k)]
    def mean(a,k):
        c=np.vstack([np.zeros((1,a.shape[1])),a.astype('d').cumsum(0)])
        return (c[1:]-c[np.maximum(0,i+1-k)])/np.minimum(i+1,k)[:,None]
    def age(bits):
        j=np.maximum.accumulate(np.where(bits,i[:,None],-1),0)
        return np.where(j>=0,t[:,None]-t[np.maximum(j,0)],4096.)
    meat=x[:,np.r_[29:33,61:67]].sum(1)
    inv=x[:,18:28]
    step=pos-prev(pos);horiz=np.linalg.norm(step[:,[0,2]],axis=1)
    stable=(abs(step[:,1])<.02)&(abs(pos[:,1]-pos[:,1].round())<.05)
    pitch=abs(x[:,8])*90;level=pitch<=18
    hand=x[:,34]>.5
    blade=x[:,23]>0
    food=meat>0
    clear=(v[:,17:21].sum(1)==0)&(x[:,3]>.97)
    flat=level&stable&hand&clear
    front=(v[:,10]>.76)&(v[:,12]>.5)&(v[:,16]<.5)
    sight=np.maximum(v[:,0]*(1-v[:,6]),v[:,5])
    last=x[:,67:100]
    timers=age(np.column_stack([last[:,[11,12,22,23]]>.5,front&level,sight>.80,food&(prev(meat)<meat),
                      inv[:,7]>prev(inv[:,7]),inv[:,6]>prev(inv[:,6]),~stable]))
    near=timers[:,1]<100
    # These are evidence features, not routing rules. Windows fit in the 256 step buffer.
    shift=np.abs(pos-pos.round())
    stone=flat&front
    ground=flat&food&(x[:,7]>.5)&(v[:,14]==0)&(v[:,15]==0)
    cue=np.column_stack([sight,sight*blade*(meat<.36),front,stone,ground,
            ground&(timers[:,6]>=200)&(timers[:,4]>=600),stable,level,clear,hand,food,near,
            v[:,11],(x[:,26]>0),x[:,7],horiz,abs(step[:,1])])
    a=np.column_stack([x[:,[0,1,3,5,6,7,8,11,14,15]],inv,meat,x[:,33:36],last[:,[1,2,4,5,6,7,11,12,14,22,23]],
        shift,abs(step[:,1]),np.clip((pos[:,1]-64)/10.,-1,1),cue,prev(cue),np.clip(timers/400,0,2),
        v[:,[0,3,4,5,6,10,11,12,13,14,15,16,17,18,19,20]],v[:,9]/10,
        p[:,IDX],prev(p[:,IDX]),b,mean(p[:,IDX],5),mean(cue,6),mean(cue,22),mean(cue,80)])
    return np.round(a.clip(-2,2),4).astype('f')

class Actor(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(d,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU())
        self.actor=nn.Linear(48,5)
        self.critic=nn.Sequential(nn.Linear(d,64),nn.Tanh(),nn.Linear(64,1))
    def forward(self,x):return self.actor(self.trunk(x)),self.critic(x).squeeze(-1)
def load_actor(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net=Actor(ck['d']);net.load_state_dict(ck['params'])
    return net.eval()
def save_actor(net,p):
    assert not p.exists(),p
    torch.save(dict(d=net.trunk[0].in_features,params=net.state_dict()),p)
def eligible(x,h3):
    return (x[:,22]>0)&(x[:,11]*24000<11119.5)&np.isin(h3,IDX)
def bias(h3):
    # A prior on the frozen H3 request. The trainable policy can override it.
    return (IDX[None,:]==np.asarray(h3)[:,None]).astype('f')*.85
def logits(net,x,prior):
    z,val=net(x)
    return z+prior,val

class HighLevel:
    def __init__(self,path,seed=None):
        self.original=Options()
        self.net=load_actor(path)
        self.seed=seed
        self.buf=deque(maxlen=256)
        self.reset()
    def reset(self):
        self.original.reset();self.buf.clear();self.choice=None;self.until=-1
        self.rng=torch.Generator().manual_seed(self.seed or 0)
        self.event=None;self.last=None;self.previous=None
    @torch.inference_mode()
    def observe(self,pov,vec,mask,xyz):
        r=self.original.observe(pov,vec,mask,xyz)
        feat=online_features(self.original)
        self.buf.append(feat);self.event=None
        h3=feat['h3'];now=int(round(float(vec[11])*24000))
        active=eligible(feat['x'][None],[h3])[0]
        v=feat['v']
        urgent=(v[11]>.62 or (v[10]>.76 and v[12]>.5 and v[16]<.5) or v[0]>.90 or v[5]>.5)
        if not active:
            self.choice=h3;self.until=-1
        elif now>=self.until or urgent or h3!=self.last:
            xx=inputs(**{k:np.stack([a[k] for a in self.buf]) for k in ('x','v','pos','p','b')})[-1]
            prior=bias([h3])[0]
            z,value=logits(self.net,torch.from_numpy(xx),torch.from_numpy(prior))
            prob=z.softmax(-1)
            a=int(z.argmax()) if self.seed is None else int(torch.multinomial(prob,1,generator=self.rng))
            self.event=dict(x=xx,prior=prior,a=a,logp=float(z.log_softmax(-1)[a]),value=float(value),t=now)
            self.choice=ACTIVE[a];self.until=now+32
        self.last=h3
        r.update(base=NAMES[h3],skill=NAMES[self.choice],changed=self.previous is not None and self.choice!=self.previous,decision=self.event is not None)
        self.previous=self.choice
        return r
