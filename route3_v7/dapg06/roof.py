"""Small balanced classifier of the teacher's shaft decisions, from standard observations."""
import numpy as np
def inputs(v):
    v=np.atleast_2d(v)
    return np.stack([np.clip(-v[:,9]*8,-1,5)/3.,(v[:,12]>0).astype(float),v[:,7],np.ones(len(v))],1)
def samples(split):
    x=np.load('../kit/'+split+'.npz')
    y=x['labels'];v=x['vec']
    sel=(v[:,48]>.5)&((y==26)|(y==27)|((y==14)&(v[:,12]>0)))
    target=np.array([26,27,14])
    return inputs(v[sel]),(y[sel,None]==target).astype(float)
if __name__=='__main__':
    x,y=samples('train');w=np.zeros((4,3))
    weights=y@(1/y.sum(0))
    for _ in range(1600):
        z=x@w;p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        w-=.25*(x.T@((p-y)*weights[:,None])+.002*w)
    np.save('roof.npy',w)
    for split in ['train','val']:
        x,y=samples(split)
        print(split,y.sum(0),y.T@np.eye(3)[(x@w).argmax(1)])
    for d in [0,1,2,3,4]:
        print(d,[round(float(v),1) for v in np.array([d/3,0,0,1])@w])
