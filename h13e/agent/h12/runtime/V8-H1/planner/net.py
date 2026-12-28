"""Causal planner. No game metadata, teacher states or targets accepted by step()."""
import torch
from torch import nn
from torch.nn import functional as F

class Planner(nn.Module):
    def __init__(self,kind='gru'):
        super().__init__()
        assert kind in ('state','gru','vision','context')
        self.kind=kind
        self.register_buffer('mu',torch.zeros(822))
        self.register_buffer('sigma',torch.ones(822))
        self.register_buffer('seen',torch.ones(10,dtype=torch.bool))
        def block(n,k,p=.10):return nn.Sequential(nn.Linear(n,k),nn.LayerNorm(k),nn.SiLU(),nn.Dropout(p))
        self.state=block(42+6+6+33,64)
        self.recent=block(178,32,.18)
        d=96
        if kind in ('vision','context'):
            self.detector=block(84,40,.15)
            self.image=block(256,32,.28)
            d+=72
        if kind=='context':
            self.context=block(204,48,.15)
            d+=48
        self.mix=block(d,80)
        if kind!='state':self.memory=nn.GRU(80,80,batch_first=True)
        self.head=nn.Sequential(block(80+(80 if kind!='state' else 0),64),nn.Linear(64,11))

    def forward(self,x,h=None):
        x=((x-self.mu)/self.sigma).clamp(-5,5)
        # Exclude the fixed task identity. Use inventory, pose, clock, history and student mask.
        s=torch.cat((x[...,:42],x[...,52:58],x[...,61:67],x[...,245:278]),-1)
        parts=[self.state(s),self.recent(x[...,67:245])]
        if self.kind in ('vision','context'):
            parts.extend((self.detector(x[...,278:362]),self.image(x[...,362:618])))
        if self.kind=='context':parts.append(self.context(x[...,618:]))
        v=self.mix(torch.cat(parts,-1))
        if self.kind!='state':
            mem,h=self.memory(v,h)
            v=torch.cat([v,mem],-1)
        z=self.head(v)
        return z[...,:10].masked_fill(~self.seen,-1.e4),z[...,10],h

    @torch.inference_mode()
    def step(self,x,h=None):
        z,c,h=self.forward(x.reshape(1,1,-1),h)
        return z[0,0].softmax(0),c[0,0].sigmoid(),h
