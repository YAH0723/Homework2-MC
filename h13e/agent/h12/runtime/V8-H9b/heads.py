"""Small weighted binary heads for two rare options, fitted on archived DAPG24 only."""
from side import *
import math
def tool_row(log,t):
    return [min(log,9)-6,float(t>=7200),1.]
def coal_row(center,q,prev,hit,confirmed,coal):
    return [float(center),q[0] if q else 0.,prev,float(hit),float(confirmed),float(coal>0),1.]
def score(row,w):
    return float(1/(1+np.exp(-np.clip(np.dot(row,w),-50,50))))
def rows(split):
    f=loads(H2/('full_oof.npz' if split=='train' else 'final/predictions.npz'))
    tools=[];ore=[]
    for j in read(H1/(split+'.json')):
        uid=j['uid']; assert job(uid)['split']==split
        ix=f['map_id']==int(uid[-2:])
        y=f['y'][ix];dense=f['dense'][ix]
        x=np.load(P/'cache'/(uid+'.npz'))['x']
        c=np.load(H2/'cues'/(uid+'.npz'))
        v,pos=c['v'],c['pose']
        side=np.load(HERE9/'side'/(uid+'.npy'))
        assert len(x)==len(side)==len(y)==len(v)==len(pos)==j['decisions']
        evidence=Evidence();prev=0
        for i in np.flatnonzero(x[:,11]<.464):
            t=round(float(x[i,11])*24000)
            if t>=11120:continue
            if dense[i] and not x[i,19:24].any():
                log=round(math.expm1(3*float(x[i,18])))
                tools.append((uid,tool_row(log,t),int(y[i]==2)))
            if not x[i,22] or x[i,27]:continue
            q=tuple(side[i]) if side[i,0] else None
            hit=bool(x[i,67+np.array([11,12,26])].any())
            s=dict(zip(('x','y','z'),pos[i]))
            s.update(ticks=t,yaw=math.degrees(math.atan2(*x[i,16:18])),pitch=float(x[i,8])*90)
            ok=bool(evidence.push(s,q,hit))
            row=coal_row(v[i,11],q,prev,hit,ok,x[i,26])
            prev=0 if hit or not q else q[0]
            if dense[i]:ore.append((uid,row,int(y[i]==6)))
    return tools,ore
def fit(data,cap):
    X=torch.tensor([r for u,r,k in data],dtype=torch.float64)
    y=torch.tensor([k for u,r,k in data],dtype=torch.float64)
    w=torch.zeros(X.size(1),dtype=X.dtype,requires_grad=True)
    ratio=min(cap,float((1-y).sum()/y.sum()))
    opt=torch.optim.LBFGS([w],max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=torch.nn.functional.binary_cross_entropy_with_logits(X@w,y,pos_weight=y.new_tensor(ratio),reduction='sum')+.18*(w[:-1]**2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().tolist()
def audit(data,w,kind):
    p=np.array([score(r,w) for u,r,k in data])
    y=np.array([k for u,r,k in data],bool)
    gate=np.array([(r[0]>=2 or (r[1] and r[0]>=-1)) if kind=='tool' else bool(r[4] or r[5]) for u,r,k in data],bool)
    pred=(p>=.55)&gate
    return dict(n=len(y),positive=int(y.sum()),matched=int((pred&y).sum()),extra=int((pred&~y).sum()),
              maps=sorted({u for (u,_,k),a in zip(data,pred) if k and a}))
if __name__=='__main__':
    train=rows('train')
    weights={};metrics={}
    for kind,data,cap in zip(('tool','coal'),train,(12,55)):
        w=fit(data,cap);weights[kind]=w
        report=dict(train=audit(data,w,kind))
        if kind=='coal':
            maps=sorted(set(u for u,r,k in data if k))
            report['leave_one_positive_map_out']={u:audit([a for a in data if a[0]==u],fit([a for a in data if a[0]!=u],cap),kind) for u in maps}
        metrics[kind]=report
    write(HERE9/'heads.json',weights)
    for kind,data in zip(('tool','coal'),rows('val')):
        metrics[kind]['val']=audit(data,weights[kind],kind)
    write(HERE9/'offline.json',metrics)
    print(weights,metrics)
