"""Verify narrow vertical gray-brown bark patches on the savanna variant."""
import numpy as np

def box(mask,h,w):
    m=np.pad(mask.astype(np.int32),((h//2+1,h//2),(w//2+1,w//2))).cumsum(0).cumsum(1)
    return m[h:,w:]-m[:-h,w:]-m[h:,:-w]+m[:-h,:-w]

def stem(img,expected=None):
    r,g,b=img.astype(np.float32).transpose(2,0,1)
    bark=(g>=24)&(g<=142)&(abs(r-g*1.06)<3)&(abs(b-g*.9)<3.5)&(r>b+4)
    if bark.sum()<26:return
    mass=box(bark,11,3)
    large=box(bark,17,7)
    yy,xx=np.ogrid[:128,:128]
    ok=(mass>=23)&(large>=31)&(yy>22)&(yy<85)&(xx>5)&(xx<122)
    if not ok.any():return
    rank=(mass/33+np.minimum(large,100)/100)*ok
    rank/=(1+abs(xx-63.5)*.014+abs(yy-63.5)*.016)
    if expected is not None:rank/=1+np.minimum(.54,abs(xx-expected)*.016)
    y,x=np.unravel_index(rank.argmax(),rank.shape)
    cols=np.where(box(bark,9,1)[y]>=5)[0]
    if len(cols)<2:return
    run=min(np.split(cols,np.flatnonzero(np.diff(cols)>2)+1),key=lambda a:np.min(abs(a-x)))
    width=int(run[-1]-run[0]+1)
    if width<2:return
    u=(int(run[0])+int(run[-1]))*.5
    if bark[63:65,63:65].sum()>=3 and run[0]<=64<=run[-1] and mass[64,64]>=18:
        u=64.;y=64
    return (.99,u,int(y),round(float(np.clip(31/width,.9,9)),2))
