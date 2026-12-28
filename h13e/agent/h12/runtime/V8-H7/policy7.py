"""Causal decoding of frozen H6. One update per observed macro."""
from pathlib import Path
import sys,json
ROOT7=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT7.parent/'V8-H56'))
from policy56 import *

class Decoder:
    def __init__(self,cost,hunt,credit):
        self.cost=cost
        self.hunt=hunt
        self.credit=credit
        self.reset()
    def reset(self):
        self.current=None
        self.challenger=None
        self.support=0.
        self.until=-1
        self.meat=0.
        self.since=0
    def step(self,z,now,meat,attack):
        # A previous swing gives a bounded, soft preference to finish the chase.
        # Cancel the preference when loot arrives, including delayed pickup.
        gain=meat>self.meat+.01
        if gain:self.until=-1
        elif self.current==1 and attack:self.until=now+112
        self.meat=meat
        adjusted=z.copy()
        if meat<.36:adjusted[1]+=self.hunt
        if self.current==1 and now<self.until:
            adjusted[1]+=self.credit*(self.until-now)/112
        new=int(adjusted.argmax())
        if self.current is None:
            self.current=new;self.since=now
        if new==self.current:
            self.challenger=None;self.support=0.
        else:
            gap=float(adjusted[new]-adjusted[self.current])
            # Repeated evidence adds up, one very strong prediction can switch immediately.
            self.support=gap+(.78*self.support if self.challenger==new else 0.)
            self.challenger=new
            threshold=self.cost*(1.45 if now-self.since<48 else 1.)
            if new==1:threshold*=.62
            if new==4:threshold*=.35
            if self.current==1 and gain:threshold*=.25
            if self.support>=threshold:
                self.current=new;self.since=now;self.challenger=None;self.support=0.
        return ACTIVE[self.current]

class Planner7(HighLevel):
    def __init__(self):
        self.cfg=json.loads((ROOT7/'lock.json').read_text(encoding='utf8'))
        self.decoder=Decoder(**self.cfg['params'])
        super().__init__(HERE/'H6.pt')
    def reset(self):
        super().reset()
        self.decoder.reset()
    @torch.inference_mode()
    def observe(self,pov,vec,mask,xyz):
        r=self.original.observe(pov,vec,mask,xyz)
        feat=online_features(self.original);self.buf.append(feat)
        self.event=None
        h3=feat['h3'];now=int(round(float(vec[11])*24000))
        if not eligible(feat['x'][None],[h3])[0]:
            self.decoder.reset();self.choice=h3
        else:
            xx=inputs(**{k:np.stack([a[k] for a in self.buf]) for k in ('x','v','pos','p','b')})[-1]
            z,_=logits(self.net,torch.from_numpy(xx),torch.from_numpy(bias([h3])[0]))
            scores=z.numpy()
            self.choice=self.decoder.step(scores,now,float(xx[20]),bool(feat['x'][78]>.5))
            self.event=dict(raw=NAMES[ACTIVE[int(z.argmax())]],scores=scores.tolist(),
                            support=self.decoder.support,credit_ticks=max(0,self.decoder.until-now))
            r.update(self.event)
        r.update(base=NAMES[h3],skill=NAMES[self.choice],changed=self.previous is not None and self.choice!=self.previous,decision=self.event is not None)
        self.previous=self.choice
        return r
