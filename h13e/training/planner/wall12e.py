"""Small learned residual option head. The previous mine probability is recurrent."""
import numpy as np
def wall_inputs(z):
    view=z[:,81:102]
    rock=view[:,10]*view[:,12]*(1-view[:,16])
    frontal=np.cos(z[:,8]*np.pi*.5)**3
    face=rock*frontal
    gear=z[:,17]
    return np.column_stack([np.ones(len(z)),gear,z[:,24]*3,z[:,28:31]*3,z[:,11]*2,z[:,7],z[:,10],
        face,face*gear,rock,frontal,view[:,11:17],z[:,102],z[:,104:114],face*z[:,109],z[:,31],
        abs(z[:,8]),z[:,80]])
class Wall:
    def __init__(self,path,base):
        self.w=np.load(path)
        self.base=base
        self.last=0.
    def __call__(self,z):
        p=self.base(z)
        x=wall_inputs(z)
        raw=x@self.w[:-1]
        for i,r in enumerate(raw):
            g=1./(1.+np.exp(-np.clip(r+self.last*self.w[-1],-35,35)))
            # Redistribute probability only within the mining family.
            p[i,5]+=g*(p[i,4]+p[i,7])
            p[i,4]*=1.-g
            p[i,7]*=1.-g
            self.last=p[i,5]
        return p
