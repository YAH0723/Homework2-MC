"""Keep H6's private scheduling state intact. Only arbitrate pursuit vs navigation."""
import sys
from pathlib import Path
ROOT8=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT8.parent/'V8-H7'))
from policy7 import Decoder,ROOT7
from policy56 import *

def arbitrate(base,proposal):
    if (base=='hunt' and proposal in ('explore','find_wall')) or (
        proposal=='hunt' and base in ('explore','find_wall')):
        return proposal
    return base

class Planner8(HighLevel):
    def __init__(self):
        params=json.loads((ROOT7/'lock.json').read_text(encoding='utf8'))['params']
        self.decoder=Decoder(**params)
        super().__init__(HERE/'H6.pt')
    def reset(self):
        super().reset()
        self.decoder.reset()
        self.executed=None

    @torch.inference_mode()
    def observe(self,pov,vec,mask,xyz):
        # original, choice, previous, last and until belong solely to H6.
        r=super().observe(pov,vec,mask,xyz)
        base=r['skill']
        feat=self.buf[-1]
        h3=feat['h3']
        active=bool(eligible(feat['x'][None],[h3])[0])
        proposal=base
        if active:
            now=int(round(float(vec[11])*24000))
            if self.event is not None:
                xx=self.event['x']
                pr=self.event['prior']
            else:
                xx=inputs(**{k:np.stack([a[k] for a in self.buf]) for k in ('x','v','pos','p','b')})[-1]
                pr=bias([h3])[0]
            z,_=logits(self.net,torch.from_numpy(xx),torch.from_numpy(pr))
            idx=self.decoder.step(z.numpy(),now,float(xx[20]),bool(feat['x'][78]>.5))
            proposal=NAMES[idx]
        else:
            self.decoder.reset()
        chosen=arbitrate(base,proposal)
        r.update(h6=base,h7=proposal,skill=chosen,active8=active,
                 changed=self.executed is not None and chosen!=self.executed,
                 hunt_override=chosen!=base)
        self.executed=chosen
        return r
