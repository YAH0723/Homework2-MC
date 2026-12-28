"""H10: public, causal low-level BC models. No task ID, seed or teacher hints as inputs."""
from pathlib import Path
import torch, numpy as np
from torch import nn
HOME10=Path(__file__).resolve().parent
TARGETS=('turn_left','turn_right','look_up','look_down','look_level','forward','forward_jump','chop','back')
RECIPES=('craft_planks','craft_stick','craft_table','place_table','craft_sword','craft_pickaxe')
ACTIONS={'tree':TARGETS,'kit':RECIPES}
THRESHOLDS={'tree':.90,'kit':.90}
def tree_features(s,kind,hit,prev,blocked):
    score,x,y,d=hit
    u=(x-63.5)/12;v=(y-63.5)/12;p=s['pitch']/60
    return [u,v,abs(u),abs(v),d/5,p,abs(p),int(kind=='trunk'),score,
        int(blocked>0),min(3,blocked)/3,float(s['dy'])]+[int(prev==a) for a in TARGETS]
def kit_features(s):
    return [min(12,s['planks'])/4,s['stick']/3,s['crafting_table'],s['table_near'],
            s['wooden_sword'],s['wooden_pickaxe'],int(s['log']>0)]
def make_net(n,c):
    return nn.Sequential(nn.Linear(n,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,c))
class Low:
    def __init__(self):
        files=torch.load(str(HOME10/'low.pt'),map_location='cpu',weights_only=True)
        self.nets={}
        for task,weights in files.items():
            self.nets[task]=[]
            for w in weights:
                model=make_net(w['0.weight'].shape[1],len(ACTIONS[task]))
                model.load_state_dict(w)
                self.nets[task].append(model.eval().requires_grad_(False))
    @torch.inference_mode()
    def predict(self,task,x):
        z=torch.tensor(x,dtype=torch.float32)
        p=torch.stack([m(z).softmax(-1) for m in self.nets[task]]).mean(0)
        j=int(p.argmax())
        return ACTIONS[task][j],float(p[j])
