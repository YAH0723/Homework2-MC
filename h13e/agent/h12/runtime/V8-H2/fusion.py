"""Calibrate with precomputed held-out predictions on the training cohort only."""
from measure import *
def prior(a):
    p=a['skill']
    last=np.roll(p,1,axis=0)
    last[np.r_[True,np.diff(a['map_id'])!=0]]=p[np.r_[True,np.diff(a['map_id'])!=0]]
    a['prev']=last
    a['variation']=np.abs(p-last).sum(axis=1)*.5
    return a

def blend(a,s):
    base=a['skill']*(1-s['gru'])+s['gru']*a['h1']
    boundary=a['change']*(1-s['bg'])+a['h1_change']*s['bg']
    score=(boundary+s['gain']*a['variation'])/(1+s['gain'])
    w=s['event']*np.clip(score[:,None]/s['th'],0,1)**2
    target=a['destination']
    p=(1-w)*base+w*target
    return p,score

def calculate(a,s):
    p,b=blend(a,s)
    return metrics(a['y'],a['c'],p,b,s['th'])

def calibrate():
    all_=prior(loads(ROOT/'full_oof.npz'))
    a=take(all_,all_['k']);d=take(all_,all_['dense'])
    base=baseline(a)
    assert base['n']==6679 and base['events']==707
    grid=[]
    for gain in [.25,.5,1.,1.5,2.]:
        for bg in [.15,.3,.45,.6]:
            boundary=a['change']*(1-bg)+a['h1_change']*bg
            score=(boundary+gain*a['variation'])/(1+gain)
            for rate in [.12,.15,.18,.21,.24]:
                t=round(float(np.quantile(score,1-rate)),6)
                for g in [0,.15,.3,.45]:
                    for event in [.25,.35,.4,.45,.5,.55]:
                        s=dict(gru=g,bg=bg,gain=gain,event=event,th=t)
                        p,b=blend(a,s)
                        m=metrics(a['y'],a['c'],p,b,t,False)
                        if m['acc']<base['acc']+.02 or m['steady']<base['steady']-.006 or m['false_change']>base['false_change']*.70 or m['joint']<.5:continue
                        utility=(.2*m['acc']+.10*m['macro']+.12*m['event_acc']+.19*m['joint']+
                                 .24*m['joint_f1']+.15*m['boundary_f1'])
                        grid.append((utility,s,m))
    top=sorted(grid,key=lambda t:-t[0])[:5]
    assert top
    s=top[0][1]
    output=dict(settings=s,top=top,base=base,selected=calculate(a,s),dense_base=baseline(d),
                dense_selected=calculate(d,s),folds=[])
    for i in range(3):
        part=take(a,(a['map_id']-1)%3==i)
        output['folds'].append(dict(base=baseline(part),selected=calculate(part,s)))
    print('settings',s)
    for k in ['base','selected','dense_base','dense_selected']:print(k,brief(output[k]))
    write(ROOT/'selected.json',output)
if __name__=='__main__':calibrate()
