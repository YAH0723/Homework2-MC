import torch,numpy as np
from torch import nn
def net():
    layers=[];ci=3
    for co,st in ((16,2),(24,1),(32,2),(32,1),(48,1),(64,1),(64,1),(64,1)):
        layers.extend([nn.Conv2d(ci,co,3,st,1,bias=False),nn.BatchNorm2d(co),nn.SiLU()])
        ci=co
    return nn.Sequential(*layers,nn.Conv2d(64,2,1))

def train():
    torch.manual_seed(943);torch.set_num_threads(3)
    model=net().cuda().to(memory_format=torch.channels_last)
    grid=torch.arange(32,device='cuda')*4.+2
    yy,xx=torch.meshgrid(grid,grid,indexing='ij')
    def load(split):
        data=np.load('calib_'+split+'.npz')
        imgs=torch.tensor(data['pov'],device='cuda').permute(0,3,1,2)
        pts=torch.tensor(data['target'],device='cuda')
        x,y,d=pts[...,0,None,None],pts[...,1,None,None],pts[...,2,None,None]
        r2=((xx-x)**2+(yy-y)**2)/(3.2+(6/d.clamp_min(1)))**2
        heat,idx=(torch.exp(-r2*.75)*(d>0)).max(1)
        depth=torch.gather(d.expand(-1,-1,32,32),1,idx[:,None]).squeeze(1)
        return imgs,heat,depth,pts,set(map(int,data['seed']))
    X,H,D,P,trainseed=load('train')
    torch.cuda.empty_cache()
    A,B,C,Q,vseed=load('val')
    assert not trainseed&vseed
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,14,eta_min=.0001)
    best=-5
    print(X.shape,A.shape,flush=True)
    for e in range(14):
        model.train()
        total=0
        for i in torch.randperm(len(X),device='cuda').split(96):
            x=X[i].float()/255;h=H[i];d=D[i]
            if torch.rand(1).item()>.5:x=x.flip(3);h=h.flip(2);d=d.flip(2)
            x=(x*torch.empty(len(i),1,1,1,device='cuda').uniform_(.8,1.18)+torch.empty(len(i),3,1,1,device='cuda').uniform_(-.035,.035)).clamp(0,1)
            z=model(x.contiguous(memory_format=torch.channels_last))
            logits=z[:,0];dist=z[:,1]
            loc=nn.functional.binary_cross_entropy_with_logits(logits,h,pos_weight=torch.tensor(30.,device=logits.device),reduction="none")
            loss=.5*loc.mean()+.025*((dist-d.clamp_min(1).log()).abs()*h).sum()/h.sum().clamp_min(1)
            opt.zero_grad();loss.backward();opt.step()
            total+=float(loss)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            z=torch.cat([model(a.float()/255) for a in A.split(128)])
            prob,idx=z[:,0].flatten(1).sigmoid().max(1)
            targ=B.flatten(1).gather(1,idx[:,None]).flatten()
            has=Q[:,0,2]>0
            hit=(targ>.25)&has
            score=float((hit&(prob>.74)).sum()/has.sum()-.55*((prob>.74)&~has).sum()/(~has).sum())
            print(e,round(total,3),round(score,4),[(th,int((hit&(prob>th)).sum()),int((~has&(prob>th)).sum())) for th in [.55,.68,.74,.82,.9]],int(has.sum()),int((~has).sum()),flush=True)
            if score>best:
                torch.save(model.state_dict(),'sight3.pt')
                best=score
if __name__=='__main__':train()
