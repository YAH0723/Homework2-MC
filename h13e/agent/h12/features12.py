"""Online and offline versions use identical, finite, causal histories."""
import numpy as np
TASKS=('explore','wood','tools','hunt','find_wall','mine','coal_torch','trench','shelter','workshop')
WINDOW=81
def build(x,v,pos,p,b,wide):
    x=x[:,:100];n=len(x);i=np.arange(n)
    def prev(a,k=1):return a[np.maximum(0,i-k)]
    def mean(a,k):
        sums=np.vstack((np.zeros((1,a.shape[1])),a.astype('d').cumsum(axis=0)))
        return (sums[i+1]-sums[np.maximum(i+1-k,0)])/np.minimum(i+1,k)[:,None]
    def peak(a,k):
        return np.maximum.reduce([prev(a,j) for j in range(k)])
    meat=x[:,np.r_[29:33,61:67]].sum(1)
    step=pos-prev(pos)
    cue=np.column_stack([v[:,0],v[:,0]*(1-v[:,6]),v[:,5],v[:,10:17],v[:,17:21].sum(1),
        v[:,11],wide,meat,np.linalg.norm(step[:,[0,2]],axis=1),np.abs(step[:,1]),
        x[:,7],abs(x[:,8]),x[:,34],x[:,67:100][:,[1,2,11,12]].sum(1)])
    inv=x[:,18:29]
    last=x[:,67:100]
    a=np.column_stack([x[:,:16],x[:,33:37],inv,meat,inv-prev(inv),meat-prev(meat),last,
        np.abs(pos-np.round(pos)),np.clip((pos[:,1]-64)/10.,-1,1),
        v[:,:21],wide,b,p,prev(p),mean(p,6),mean(p,24),mean(p,80),
        prev(cue),mean(cue,6),mean(cue,22),mean(cue,80),peak(cue[:,[0,1,2,11,12]],5),
        np.linalg.norm(pos-prev(pos,12),axis=1),np.linalg.norm(pos-prev(pos,64),axis=1)])
    return np.round(np.clip(a,-64,64),4).astype('f')
