"""Online-compatible context calculated only from previous and current public inputs."""
import torch
from collections import deque
class Context:
    def __init__(self):
        self.inputs=deque(maxlen=97)
    def update(self,x):
        self.inputs.append(x)
        return augment(torch.stack(list(self.inputs)))[-1]

def augment(x):
    # Extended history for displacement, inventory, lighting, tool selection and vision.
    t=x[:,11:12]
    yaw=x[:,16:18]
    move=x[:,100:101]
    motion=yaw*move
    items=torch.cat((x[:,18:28],x[:,29:33],x[:,61:67]),1)
    count=torch.expm1(items*3).clamp(0,64)
    prev=torch.cat([count[:1],count[:-1]],0)
    hint=x[:,278:305].reshape(-1,3,9).max(2).values
    ore=x[:,317:335].reshape(-1,9,2).max(1).values
    color=x[:,335:362].reshape(-1,3,9)
    green=(color[:,1,:]-color[:,0,:]).mean(-1,keepdim=True)
    obs=torch.cat((t,motion,move,x[:,7:9],x[:,10:11],x[:,12:14],x[:,19:21],
                   x[:,22:24],x[:,25:27],x[:,33:36],hint,ore,green),1)
    offset=torch.arange(len(x),device=x.device)
    cum=torch.cat([torch.zeros_like(obs[:1]),obs.cumsum(0)],0)
    extra=[count.clamp(0,12)/8.,(count-prev).clamp(-1,1),(count>0).float()]
    for width in [8,32,96]:
        a=(offset-width).clamp_min(0)
        means=(cum[1:]-cum[a])/(offset+1-a).unsqueeze(1)
        extra.append(means)
        extra.append(obs-means)
    return torch.cat([x,*extra],1)
