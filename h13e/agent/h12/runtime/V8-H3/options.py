"""Causal option termination. Only the learner's own active option is carried."""
from pathlib import Path
import sys,numpy as np
HOME=Path(__file__).resolve().parent
H2=HOME.parent/'V8-H2'
sys.path[:0]=[str(H2),str(HOME.parent/'V8-H1'/'planner')]
from signals import read,write,sha,NAMES,P,H1
from forest_array import Forest
from fusion import prior,blend,loads
OUT=HOME/'final'
BINS=[16,48,128,320]

def extract(p,b,x,v,pos):
    n=len(p);i=np.arange(n)
    def lag(z,k=1):return z[np.maximum(i-k,0)]
    def mean(z,k):
        c=np.vstack([np.zeros((1,z.shape[1])),np.cumsum(z,0,dtype='d')])
        return (c[1:]-c[np.maximum(0,i+1-k)])/np.minimum(k,i+1)[:,None]
    hist=np.stack([p,lag(p),lag(p,2),mean(p,4),mean(p,12),mean(p,32)],1)
    t=np.rint(x[:,11]*24000).astype('i')
    inv=np.column_stack([x[:,18:29],x[:,np.r_[29:33,61:67]].sum(1)])
    views=v[:,[0,3,4,5,6,9,10,11,12,13,14,15,16]]
    public=np.column_stack([b,lag(b),p.max(1),abs(p-lag(p)).sum(1),
        inv,inv-lag(inv),inv-lag(inv,6),x[:,[0,1,3,7,8,11,12,13,14,15,34,35]],
        x[:,67:100].argmax(1),views,mean(views,6),
        np.linalg.norm(pos-lag(pos),axis=1),np.linalg.norm(pos-lag(pos,8),axis=1)])
    return np.round(public,4).astype('f'),np.round(hist,4).astype('f'),t

def pair(z,h,i,old,new,age):
    a=h[i,:,old];b=h[i,:,new]
    return np.column_stack([z[i],old,new,age,a,b,np.round(b-a,4)]).astype('f')

def load(split):
    train=split=='train'
    a=prior(loads(H2/('full_oof.npz' if train else 'final/predictions.npz')))
    p,b=blend(a,read(H2/'final/freeze.json')['settings'])
    if not train:assert np.allclose(p,a['prob'])
    js=read(H1/(split+'.json'))
    assert len(set(j['seed'] for j in js))==len(js)==(30 if train else 10)
    assert train or not set(j['seed'] for j in js).intersection(read(OUT/'lock.json')['seeds'])
    episodes=[]
    for j in js:
        uid=j['uid'];ix=np.flatnonzero(a['map_id']==int(uid[-2:]))
        assert len(ix)==j['decisions'] and (np.diff(ix)==1).all()
        with np.load(P/'cache'/(uid+'.npz')) as q:x=q['x']
        with np.load(H2/'cues'/(uid+'.npz')) as q:z,h,t=extract(p[ix],b[ix],x,q['v'],q['pose'])
        episodes.append(dict(uid=uid,p=p[ix],b=b[ix],z=z,h=h,t=t,top=p[ix].argmax(1),
                             **{k:a[k][ix] for k in ['y','dense','k','c']}))
    return episodes

def decode(e,model,thresholds):
    # Cache every plausible active option in a batch. Long-held unusual states
    # are looked up on demand, exactly like online execution.
    top=e['top'];n=len(top);t=e['t'];i=np.arange(n)
    seen=np.maximum.accumulate(np.where(np.arange(10)==top[:,None],i[:,None],-1000),0)
    ix,old=np.where((seen>=i[:,None]-40)&(np.arange(10)!=top[:,None]))
    a=np.tile(np.arange(5),len(ix));ix=ix.repeat(5);old=old.repeat(5)
    cache=np.full((n,10,5),-1.)
    def predict(v):
        return model.predict(v,num_threads=3) if hasattr(model,'predict') else model(v)
    if len(ix):cache[ix,old,a]=predict(pair(e['z'],e['h'],ix,old,top[ix],a))
    pred=np.full((len(thresholds),n),top[0],dtype='i')
    start=np.full(len(pred),t[0]);thresholds=np.asarray(thresholds)
    for j in range(1,n):
        old=pred[:,j-1];new=top[j];pred[:,j]=old
        if (old==new).all():continue
        age=np.searchsorted(BINS,t[j]-start,side='right')
        missing=(old!=new)&(cache[j,old,age]<0)
        if missing.any():
            sel=np.full(missing.sum(),j)
            cache[j,old[missing],age[missing]]=predict(pair(e['z'],e['h'],sel,old[missing],top[sel],age[missing]))
        go=(old!=new)&(cache[j,old,age]>=thresholds)
        start[go]=t[j];pred[go,j]=new
    return pred

class Options:
    def __init__(self):
        from scheduler import Scheduler
        from collections import deque
        self.lock=read(OUT/'lock.json')
        for k,d in self.lock['sha'].items():assert sha(HOME/k)==d,k
        self.head=Forest(OUT/'gate.npz')
        self.base=Scheduler()
        self.buf=deque(maxlen=32)
        self.reset()
    def reset(self):
        self.base.reset();self.buf.clear();self.current=None;self.start=0
    def choose(self,p,b,x,v,pos):
        self.buf.append((p,b,x,v,pos))
        z,h,t=extract(*map(np.asarray,zip(*self.buf)))
        new=int(np.argmax(p));now=int(t[-1]);old=self.current
        score=None
        if old is not None and new!=old:
            age=np.searchsorted(BINS,now-self.start,side='right')
            score=float(self.head(pair(z,h,[-1],[old],[new],[age]))[0])
        if old is None or (score is not None and score>=self.lock['threshold']):
            self.start=now;self.current=new
        return dict(skill=NAMES[self.current],candidate=NAMES[new],confidence=float(p[new]),
                    elapsed=now-self.start,exit_score=score,changed=old is not None and old!=self.current)
    def observe(self,pov,vec,mask,xyz):
        r=self.base.observe(pov,vec,mask,xyz)
        x,_,v,pos=self.base.history[-1]
        return self.choose(np.asarray(r['distribution']),r['change_score'],x,v,pos)
