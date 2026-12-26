"""All distances are estimated in the student view. No access to world blocks."""
import math
from stem import stem
import numpy as np
import torch

def wrap(a):return (a+180)%360-180

def project(s,u,v,d):
    p=math.radians(s['pitch'])
    h=(u-63.5)/31.;w=(v-63.5)/31.
    f=math.cos(p)-w*math.sin(p)
    angle=math.radians(s['yaw'])+math.atan2(h,f)
    radius=d*math.hypot(f,h)/math.sqrt(1+w*w+h*h)
    return (s['x']-math.sin(angle)*radius,s['z']+math.cos(angle)*radius)

class Memory:
    ttl={'tree':1800,'animal':220,'coal':5400}
    def __init__(self):
        self.data={}
    def store(self,s,key,obs):
        if obs is None:return
        score,u,v,d=obs
        x,z=project(s,u,v,d)
        old=self.data.get(key)
        n=1
        if old:
            if math.hypot(old['x']-x,old['z']-z)<(6 if key!='animal' else 3):
                n+=old['n']
                a=.65 if key=='animal' or d<4 else .42
                x,z=a*x+(1-a)*old['x'],a*z+(1-a)*old['z']
            elif score<old['score']-.06 and s['ticks']-old['t']<64:return
        self.data[key]=dict(t=s['ticks'],score=round(float(score),3),x=round(x,2),z=round(z,2),n=n)
    def forget(self,key):self.data.pop(key,None)
    def bearing(self,s,key):
        if key not in self.data:return
        r=self.data[key];dx=r['x']-s['x'];dz=r['z']-s['z']
        return wrap(math.degrees(math.atan2(-dx,dz))-s['yaw']),math.hypot(dx,dz)
    def expire(self,s):
        for key in tuple(self.data):
            if s['ticks']-self.data[key]['t']>self.ttl[key]:self.forget(key)

def landscape(img):
    r,g,b=img.astype(np.int16).transpose(2,0,1)
    sand=(r>139)&(g>130)&(r-b>20)&(g-b>15)&(abs(r-g)<36)
    green=(g>42)&(g>r*.86)&(g>b*1.5)&(b<91)&(r>g*.46)&~sand
    water=(b>77)&(b>r+34)&(b>g+26)&(g<163)
    ground=np.s_[56:105,40:88]
    return int(sand[48:].sum()),float((green*1.5-sand*1.1-water*1.8)[ground].mean())

def tree_view(net,img,pitch,expected=None):
    verified=stem(img,expected)
    if verified:return 'trunk',verified
    z=net(torch.from_numpy(img.copy()).permute(2,0,1)[None].float()/255)[0]
    prob=z[:3].softmax(0).detach().numpy()
    dist=z[3].detach().clamp(-.69,2.78).exp().numpy()
    r,g,b=img.astype(np.int16).transpose(2,0,1)
    yy,xx=np.mgrid[0:32,0:32]
    valid=(xx>=3)&(xx<=29)&(yy>=4)&(yy<=23)
    trunk=prob[1]*valid
    # Reject unsupported detections on massed sand or dirt faces.
    sand=(r>70)&(abs(r-g)<.10*g)&(b<.84*g)&(b>.59*g)
    fresh=(g>r*1.04)&(g>b*1.22)
    leaf_context=(g>17)&(g<99)&(b<g*.50)&(g>r*.88)
    if sand.sum()>2800 and (fresh|leaf_context).sum()<100:return None,None
    # Reject sand/stone/sky patches. Keep gray bark if it has strong vertical support.
    def local(a):
        return a[:128,:128].reshape(32,4,32,4).mean((1,3))
    if (fresh|leaf_context).sum()<100 and abs(pitch)<35:
        trunk*=prob[1]>.999
    gray=local((abs(r-g)<8)&(abs(b-g)<9))
    trunk*=((gray<.82)|(prob[1]>.993))&(local(r)<199)
    support=sum(np.roll(trunk,j,0) for j in (-2,-1,1,2))
    q=trunk*(.6+.35*np.clip(support,0,2)+.4*(trunk>.97))/(1+.008*abs(xx-16)+.014*abs(yy-16))
    # Keep the current stem near the center instead of oscillating between peaks.
    if expected is not None:q/=1+np.minimum(2.,abs(xx*4-expected)/15.)
    q*=1+.40*(abs(xx-16)<=2)
    y,x=np.unravel_index(q.argmax(),q.shape)
    if trunk[y,x]>.88 and (support[y,x]>.84 or trunk[y,x]>.995):
        close=(abs(xx-x)<=2)&(abs(yy-y)<=4)&(trunk>.67)
        w=trunk*close
        u=float((w*xx).sum()/w.sum())*4
        v=float((w*yy).sum()/w.sum())*4
        if trunk[16,16]>.83:u=v=64.
        return 'trunk',(round(float(trunk[y,x]),3),round(u,1),round(v,1),round(float(dist[y,x]),2))
    if abs(pitch)>34:return None,None
    # Distant broad crowns occupy just a handful of pixels above the horizon.
    olive=(g>20)&(g<105)&(g>r*.84)&(g<r*2.15)&(b<g*.52)
    sky=(b>142)&(b>r+26)&(b>g+9)
    def box(a,rad):
        m=np.pad(a.astype(int),rad).cumsum(0).cumsum(1)
        n=rad*2
        return (m[n:,n:]-m[:-n,n:]-m[n:,:-n]+m[:-n,:-n])[::4,::4]
    dense=box(olive,5)
    edge=(box(sky,10)>36)&(dense>36)&(yy*4<60-31*math.tan(math.radians(pitch)))
    leaf=prob[2]
    crown=valid&(((leaf>.82)&(dense>=7))|((leaf>.95)&(yy<17))|edge)
    rank=crown*(leaf+.58*edge+.35*dense/100)/(1+.02*abs(xx-16))
    if expected is not None:rank/=1+np.minimum(2.,abs(xx*4-expected)/18.)
    if not crown.any():return None,None
    y,x=np.unravel_index(rank.argmax(),rank.shape)
    depth=max(8. if edge[y,x] else 4.,float(dist[y,x]))
    return 'crown',(round(max(.72,float(leaf[y,x])),3),int(x*4),int(y*4),round(depth,2))

def coal_view(net,img):
    pts=[(x,y) for y in (44,56,68,80) for x in (28,40,52,64,76,88,100)]
    patches=np.stack([img[y-8:y+8,x-8:x+8] for x,y in pts])
    gray=(np.ptp(patches,axis=3)<18)
    lumin=patches.mean(3)
    ok=(gray.mean((1,2))>.53)&((gray&(lumin<57)).sum((1,2))>6)&((gray&(lumin>88)).sum((1,2))>25)
    if not ok.any():return
    ids=np.flatnonzero(ok)
    probs=net(torch.from_numpy(patches[ids])).softmax(1)[:,2].detach().numpy()
    j=int(probs.argmax())
    if probs[j]>.88:
        x,y=pts[ids[j]]
        return round(float(probs[j]),3),x,y,4.5
