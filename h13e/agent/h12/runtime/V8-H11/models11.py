from pathlib import Path
import torch
from torch import nn
from features11 import ACT,CONF
ROOT11=Path(__file__).resolve().parent
def network(width,classes):
    return nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,classes))
def load_group(k,states):
    models=[]
    for w in states:
        m=network(w['0.weight'].shape[1],len(ACT[k]))
        m.load_state_dict(w)
        models.append(m.eval().requires_grad_(False))
    return models
class Heads:
    def __init__(self):
        weights=torch.load(str(ROOT11/'actions.pt'),map_location='cpu',weights_only=True)
        self.groups={k:load_group(k,v) for k,v in weights.items()}
    @torch.inference_mode()
    def predict(self,k,x):
        v=torch.tensor(x,dtype=torch.float32)
        p=torch.stack([m(v).softmax(-1) for m in self.groups[k]]).mean(0)
        j=int(p.argmax())
        return ACT[k][j],float(p[j])
