"""Causal extra signals from public position, RGB detectors and action history."""
import numpy as np

def temporal(x,xyz,v):
    n=len(x);i=np.arange(n)
    t=np.rint(x[:,11]*24000).astype('d')
    def lag(z,k=1):return z[np.maximum(i-k,0)]
    def mean(a,k):
        total=np.vstack([np.zeros((1,a.shape[1])),np.cumsum(a,axis=0,dtype=np.float64)])
        return (total[1:]-total[np.maximum(0,i+1-k)])/np.minimum(i+1,k)[:,None]
    def elapsed(b):
        j=np.maximum.accumulate(np.where(b,i[:,None],-10000),0)
        dt=t[:,None]-t[np.maximum(j,0)]
        return np.where((j>=0)&(i[:,None]-j<128),dt,3000.)
    ix=x[:,67:100];pitch=x[:,8]*90
    hand=x[:,33:36]
    meat=x[:,np.r_[29:33,61:67]].sum(1)
    inventory=x[:,18:29]
    delta=inventory-lag(inventory)
    hot=np.column_stack([v[:,0],v[:,1],v[:,5],v[:,10],v[:,11],v[:,12],v[:,16:21]])
    shift=xyz-lag(xyz)
    step=np.linalg.norm(shift[:,[0,2]],axis=1)
    y=xyz[:,1]
    dxyz=np.abs(xyz-np.round(xyz))
    local=np.column_stack((y,dxyz,dxyz[:,[0,2]].min(1),shift[:,1],np.abs(shift[:,1]),step,t-lag(t)))
    activity=np.column_stack([step,abs(shift[:,1]),step<.15,abs(shift[:,1])<.02,
                    ix[:,[1,2,11,12,14]],hand[:,1:3],x[:,[7,8]],hot])
    stimulus=np.column_stack([v[:,0]>.8,v[:,0]>.92,v[:,3:6],v[:,10]>.76,v[:,12],v[:,17:21],
                    np.abs(shift[:,1])>.02,step>.3,delta[:,0]>0,delta[:,4]>0,delta[:,5]>0,
                    delta[:,7]>0,meat>lag(meat),ix[:,[11,12,14,20,21,22,23]]])
    blocks=[v,hot-lag(hot),local,elapsed(stimulus),elapsed(lag(stimulus)),lag(hot)]
    # Interaction features for first contact. No action or task is forced.
    level=np.abs(pitch)<=18
    stable=(abs(shift[:,1])<.02)&(dxyz[:,1]<.05)
    pick=hand[:,1]>.5
    front=v[:,10]*v[:,12]*(1-v[:,16])
    rock=front*level*stable*pick
    food=(meat>0)
    softground=(v[:,13]+v[:,15]+(x[:,7]>0))*level*stable*pick*food
    blade=(inventory[:,5]>0)
    prey=np.maximum(v[:,0]*(1-v[:,6]),v[:,5])*(meat<.36)*blade
    looking=level*stable*pick
    ready=softground*(np.abs(shift[:,1])<.001)*(v[:,18]==0)*(v[:,20]==0)
    before_hit=elapsed(ix[:,12:13]>.5).ravel()
    signals=np.column_stack((front,rock,rock*(before_hit>40),rock*(before_hit>112),rock*(before_hit>320),
        softground,ready,prey,prey*pick,prey*level,prey*(v[:,9]<8),prey*stable,
        v[:,0]*blade,looking,stable*level*blade,(v[:,0]>.89)*blade,
        np.maximum(0,inventory[:,0]-lag(inventory[:,0])),(delta[:,4]>0)*inventory[:,4],
        (ix[:,20]>0)*inventory[:,4],x[:,12]*ix[:,14],x[:,12]*lag(ix[:,27],2),
        np.abs(x[:,9]-lag(x[:,9]))*pick))
    blocks.extend([signals,signals-lag(signals),elapsed(signals>.5),elapsed(lag(signals)>.5)])
    for k in (3,12,32,90):
        turn=np.arctan2(x[:,16],x[:,17])
        dxz=(xyz-lag(xyz,k))[:,[0,2]]
        net=np.linalg.norm(dxz,axis=1)
        h=mean(activity,k)
        blocks.extend([h,np.column_stack([net,net/np.maximum(.1,h[:,0]*np.minimum(i+1,k)),
                    y-lag(y,k),np.cos(turn-lag(turn,k)),pitch-lag(pitch,k)])])
    return np.round(np.column_stack(blocks).astype('f'),4)
