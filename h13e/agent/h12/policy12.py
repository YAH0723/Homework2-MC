"""Direct task choices. No teacher, fixed schedule, score or world seed in this module."""
import sys
from collections import deque
from pathlib import Path
import numpy as np
import torch
from features12 import build,WINDOW,TASKS
HOME12=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME12/'runtime/V8-H11'))
from policy11b import Controller11b,H4,closer,f11
from control import MACROS
import policy9
policy9.MACROS=MACROS
from scheduler import Scheduler
from forest_array import Forest
from landmarks import coal_view

class Direct:
    def __init__(self):
        self.encoder=Scheduler()
        self.net=Forest(HOME12/'tasks.npz')
        self.reset()
    def reset(self):
        self.buf=deque(maxlen=WINDOW)
        self.encoder.reset()
    @torch.inference_mode()
    def choose(self,obs,s):
        pov=obs['pov']
        raw=self.encoder.observe(pov,obs['vec'],obs['mask'],[s['x'],s['y'],s['z']])
        x,_,v,pos=self.encoder.history[-1]
        # Match H9's cached auxiliary detector. This feature does not mask any option.
        q=coal_view(self.encoder.sensors.ore,pov) if x[22]>0 and x[11]<.47 and not x[27] else None
        self.buf.append((x[:100],v,pos,np.asarray(raw['distribution']),raw['change_score'],np.float32(q[0] if q else 0.)))
        z=build(*map(np.asarray,zip(*self.buf)))[-1:]
        p=self.net(z)[0]
        return dict(skill=TASKS[int(p.argmax())],probs=p.tolist(),confidence=float(p.max()),encoder_task=raw['skill'])

class Controller12(Controller11b):
    def __init__(self,planner=None):
        super().__init__(planner=planner if planner is not None else Direct())
        from mining13d import Mining
        self.mining=Mining()
        self.goal=None
    def request(self,obs,s):
        r=self.planner.choose(obs,s)
        from adjust import late_tools
        late_tools(self,s,r)
        r.update(changed=self.goal is not None and self.goal!=r['skill'],h9_reason='')
        return r
    def execute(self,k,obs,s):
        assert k==self.decision['skill'] and k in TASKS
        camp=('shelter','workshop')
        # Relative time for the camp's dry-site check starts at its first selection.
        if k not in camp:self.deadline=24000
        elif self.goal not in camp:self.deadline=s['ticks']+480
        if self.collect9 and (k!='hunt' or s['ticks']>=self.collect9.until):self.collect9=None
        mode=self.mining.select(self,s,k)
        if mode not in ('mine','trench') and self.probe is not None:
            self.mine.stop(self,s,'option')
            self.bail=[]
        self.goal=k
        self.mine.goal=mode
        # Share the pickaxe action vocabulary while keeping the two entry modes distinct.
        branch='mine' if mode=='trench' else mode
        out=super().execute(branch,obs,s)
        assert self.intent==branch and self.goal==k
        if self.probe is not None:
            assert (self.mine.goal,self.mine.source) in (('trench','ground'),('mine','wall'))
        return out
