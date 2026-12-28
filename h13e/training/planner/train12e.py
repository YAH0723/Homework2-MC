from train12 import *
from wall12e import Wall,wall_inputs
from scipy.optimize import minimize
def fit():
    tr=dataset('train')
    parts=[];targets=[]
    for d in tr:
        sel=d['dense'] & np.isin(d['y'],[4,5,7]);active=(d['y']==5)&sel
        parts.append(np.column_stack((wall_inputs(d['z']),np.r_[False,active[:-1]]))[sel])
        targets.append(active[sel])
    x=np.concatenate(parts).astype('d')
    y=np.concatenate(targets).astype(float)
    entry=(y==1)&(x[:,-1]==0)
    print(len(x),int(y.sum()),int(entry.sum()),flush=True)
    weight=1.+entry*15.
    def loss(w):
        a=x@w
        err=np.logaddexp(0,a)-y*a
        return weight@err+0.5*w@w,x.T@(weight*(1./(1.+np.exp(-a))-y))+w
    res=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    assert res.success
    with (ROOT/'wall_e.npy').open('xb') as f:np.save(f,res.x)
def review():
    base=Forest(ROOT/'tasks.npz')
    val=dataset('val')
    entries=hits=spur=0
    for d in val:
        q=Wall(ROOT/'wall_e.npy',base)(d['z'])
        d['pred']=q
        y=d['y'];a=q.argmax(1)
        starts=np.flatnonzero((y==5)&(np.r_[-1,y[:-1]]!=5)&d['dense'])
        entries+=len(starts);hits+=int((a[starts]==5).sum())
        pred=np.flatnonzero((a==5)&(np.r_[-1,a[:-1]]!=5)&d['dense'])
        spur+=sum(5 not in y[max(i-2,0):i+3] for i in pred)
    lookup={id(d['z']):d['pred'] for d in val}
    m=evaluate(val,lambda z:lookup[id(z)])
    print(entries,hits,spur,m['accuracy'],m['switch_hits'],np.diag(m['confusion']),np.array(m['confusion'])[:,5])
    save(ROOT/'offline_e.json',dict(val=m,entries=entries,hits=hits,unmatched=spur,base=digest(ROOT/'tasks.npz'),residual=digest(ROOT/'wall_e.npy')))
if __name__=='__main__':fit();review()
