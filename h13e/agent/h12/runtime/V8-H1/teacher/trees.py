"""Trunk and foliage classifier with an auxiliary ray range estimate.
Dense evaluation uses the same receptive field as a center-patch prediction."""
from pathlib import Path
import numpy as np,torch,json
from torch import nn
def net():
    stack=[];c=3
    for co,stride in ((24,1),(24,2),(32,1),(32,2),(48,1),(48,1)):
        stack.extend([nn.Conv2d(c,co,3,stride,1,bias=False),nn.BatchNorm2d(co),nn.SiLU()])
        c=co
    return nn.Sequential(*stack,nn.Conv2d(c,4,1))
def load():
    m=net();m.load_state_dict(torch.load(Path(__file__).resolve().with_name('trees.pt'),map_location='cpu',weights_only=True));return m.eval()
def train():
    torch.manual_seed(5067);torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    def data(split):
        f=np.load('tree_'+split+'.npz')
        x,y,d=(torch.as_tensor(f[k],device=device) for k in ['x','y','d'])
        return x.permute(0,3,1,2).float()/255,y,d,set(f['groups']),len(f['uids'])
    X,Y,D,A,n=data('train');x,y,d,B,m=data('val')
    assert A.isdisjoint(B)
    model=net().to(device=device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.006)
    freq=torch.bincount(Y).float()
    weights=(freq.max()/freq).sqrt().clamp_max(3)
    best=-1.;history=[]
    print(device,n,m,len(Y),len(y),freq,flush=True)
    for epoch in range(18):
        model.train()
        if epoch in (11,15):opt.param_groups[0]['lr']*=.25
        for ix in torch.randperm(len(X),device=device).split(256):
            inputs=X[ix]
            if torch.rand(()).item()<.5:inputs=inputs.flip(-1)
            inputs=(inputs*(.72+.56*torch.rand(len(ix),1,1,1,device=device))).clamp(0,1)
            z=model(inputs)[:,:,4,4]
            mask=(Y[ix]!=0)&(D[ix]>.1)
            err=nn.functional.smooth_l1_loss(z[:,3],D[ix].clamp(.5,16).log(),reduction='none')
            loss=nn.functional.cross_entropy(z[:,:3],Y[ix],weight=weights)+.34*(mask*err).sum()/mask.sum().clamp_min(1)
            opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            z=torch.cat([model(b)[:,:,4,4] for b in x.split(256)])
            pred=z[:,:3].argmax(1)
            mat=torch.bincount(3*y+pred,minlength=9).reshape(3,3).cpu().numpy()
            f=2*mat.diagonal()/(mat.sum(1)+mat.sum(0))
            score=float(.65*f[1]+.35*f[2])
            rep=dict(epoch=epoch+1,f1=f.tolist(),matrix=mat.tolist())
            history.append(rep);print(epoch+1,f.round(3),flush=True)
            if score>best:
                best=score;keep=rep;torch.save(model.state_dict(),'trees.pt')
    Path('tree_fit.json').write_text(json.dumps(dict(train=n,val=m,rows=[len(Y),len(y)],best=keep,history=history),indent=2))
    print('best',keep)
if __name__=='__main__':train()
