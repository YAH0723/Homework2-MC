import torch,numpy as np
from torch import nn
class Ore(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Sequential(nn.Conv2d(5,24,3,padding=1),nn.BatchNorm2d(24),nn.SiLU(),
            nn.Conv2d(24,32,3,padding=1),nn.BatchNorm2d(32),nn.SiLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,48,3,padding=1),nn.BatchNorm2d(48),nn.SiLU(),nn.MaxPool2d(2),
            nn.Conv2d(48,48,3,padding=1),nn.BatchNorm2d(48),nn.SiLU(),nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),nn.Linear(192,3))
    def forward(self,img):
        x=img.permute(0,3,1,2).float()/255.
        mono=x.mean(1,keepdim=True)
        mean=mono.mean((2,3),keepdim=True)
        diff=(mono-mean)/(mean+.02)
        return self.head(torch.cat([x,diff*4,diff/(diff.square().mean((2,3),keepdim=True)+.0001).sqrt()],1))
if __name__=='__main__':
    from pathlib import Path
    import json
    torch.manual_seed(11506)
    def read(s):
        with np.load(s+'_mine.npz') as f:
            return torch.tensor(f['pov'][:,54:74,54:74],device='cuda'),torch.tensor(f['ray'],device='cuda')
    x,y=read('train');vx,vy=read('val')
    model=Ore().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    best=0.
    pos=torch.where(y==2)[0]
    for ep in range(18):
        if ep==12:opt.param_groups[0]['lr']=.0005
        model.train()
        for ix in torch.randperm(len(x),device='cuda').split(256):
            idx=torch.cat((ix,pos[torch.randint(len(pos),(19,),device='cuda')]))
            img=x[idx]
            h,w=torch.randint(1,4,(2,)).tolist()
            img=img[:,h:h+16,w:w+16].rot90(int(torch.randint(4,(1,))),(1,2))
            if torch.rand(1).item()<.5:img=img.flip(2)
            z=model(img)
            loss=nn.functional.cross_entropy(z,y[idx])
            opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            z=torch.cat([model(b[:,2:18,2:18]) for b in vx.split(256)])
            mat=torch.bincount(vy*3+z.argmax(1),minlength=9).reshape(3,3).cpu().numpy()
            f=2*mat.diagonal()/(mat.sum(0)+mat.sum(1))
            score=float(.3*f[1]+.7*f[2]);print(ep+1,mat.tolist(),f,flush=True)
            if score>best:
                best=score
                torch.save(model.state_dict(),'ore.pt')
                Path('ore.json').write_text(json.dumps(dict(epoch=ep+1,confusion=mat.tolist(),f1=f.tolist()),indent=2))
