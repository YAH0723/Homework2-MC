from pathlib import Path
import torch
from torch import nn
import numpy as np
class Mine(nn.Module):
    def __init__(self,d,n):
        super().__init__()
        self.cnn=nn.Sequential(nn.Conv2d(3,24,3,padding=1),nn.BatchNorm2d(24),nn.ReLU(),
            nn.Conv2d(24,32,3,stride=2,padding=1),nn.BatchNorm2d(32),nn.ReLU(),
            nn.Conv2d(32,48,3,stride=2,padding=1),nn.BatchNorm2d(48),nn.ReLU(),
            nn.Conv2d(48,64,3,stride=2,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.Flatten(),
            nn.Linear(1024,96),nn.ReLU())
        self.block=nn.Linear(96,3)
        self.act=nn.Sequential(nn.Linear(96+d,128),nn.ReLU(),nn.Dropout(.12),nn.Linear(128,n))
    def forward(self,rgb,v):
        h=self.cnn(rgb.permute(0,3,1,2).float()/255.)
        return self.block(h),self.act(torch.cat((h,v),1))
def load():
    c=torch.load(Path(__file__).resolve().with_name('mine.pt'),map_location='cpu',weights_only=True)
    m=Mine(c['d'],c['n']);m.load_state_dict(c['model']);return m.eval()
def scan(net,img,v):
    # each neighboring crop corresponds to roughly one small camera turn
    points=[(0,0),(-9,0),(9,0),(0,-9),(0,9),(-18,0),(18,0)]
    x=np.stack([img[48+y:80+y,48+x:80+x] for x,y in points])
    ray,act=net(torch.from_numpy(x),torch.as_tensor(v,dtype=torch.float32)[None].expand(len(x),-1))
    return ray.softmax(1).detach().numpy(),act[0].detach().numpy()
