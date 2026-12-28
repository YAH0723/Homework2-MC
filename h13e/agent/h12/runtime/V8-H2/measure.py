"""Score boundary decisions and skill IDs separately and together."""
import numpy as np
from signals import ROOT,read,write,NAMES

def combine(a,s):
    p=(1.-s['gru'])*a['skill']+s['gru']*a['h1']
    score=(1.-s['boundary_gru'])*a['change']+s['boundary_gru']*a['h1_change']
    w=(s['event']*np.clip(score/s['threshold'],0.,1.)**2)[:,None]
    p=(1.-w)*p+w*a['destination']
    return p,score

def ratio(a,b):return round(float(a)/max(1,int(b)),6)
def metrics(y,c,p,b,th=.5,detail=True):
    pred=p.argmax(1)
    good=pred==y
    alarm=b>th;tp=(alarm&c).sum()
    joint=(good&alarm&c).sum()
    cm=np.bincount(y*10+pred,minlength=100).reshape(10,10)
    count=cm.sum(1);f=2*cm.diagonal()/np.maximum(1,count+cm.sum(0))
    r=dict(n=len(y),events=int(c.sum()),acc=ratio(good.sum(),len(y)),macro=round(float(f[count>0].mean()),6) if len(y) else None,
           event_acc=ratio((good&c).sum(),c.sum()),steady=ratio((good&~c).sum(),(~c).sum()),
           joint=ratio(joint,c.sum()),joint_f1=ratio(2*joint,c.sum()+alarm.sum()),
           precision=ratio(tp,alarm.sum()),recall=ratio(tp,c.sum()),boundary_f1=ratio(2*tp,c.sum()+alarm.sum()),
           correct=int(good.sum()),alarms=int(alarm.sum()),true_change=int(tp),false_change=int(alarm.sum()-tp),
           event_right=int((good&c).sum()),joint_n=int(joint))
    if detail:r.update(confusion=cm.tolist(),labels=count.tolist())
    return r

def loads(p):
    with np.load(p,allow_pickle=False) as d:return dict(d)
def take(a,sel):return {k:v[sel] for k,v in a.items()}
def baseline(a):
    return metrics(a['y'],a['c'],a['h1'],a['h1_change'])
def evaluate(a,s,detail=True):
    p,b=combine(a,s)
    return metrics(a['y'],a['c'],p,b,s['threshold'],detail)
def brief(m):
    return {k:round(m[k],4) for k in ('acc','macro','event_acc','steady','joint','joint_f1','precision','recall','boundary_f1','false_change')}

if __name__=='__main__':
    a=loads(ROOT/'oof.npz')
    k=take(a,a['k'])
    print('base',brief(baseline(k)))
    for th in [.15,.25,.35,.45,.55]:
        s=dict(gru=0.,event=0.,boundary_gru=0.,threshold=th)
        print(th,brief(evaluate(k,s)), 'dense f1',evaluate(a,s)['boundary_f1'])
    print('event only',brief(metrics(k['y'],k['c'],k['destination'],k['change'],.35)))
