"""Features at decision time. Only measurements and commands already sent."""
import math
import numpy as np
ACT={'mine':('chop','forward','look_down','look_level','sneak','turn_left','turn_right','look_up'),
     'site':('forward_jump','sneak','turn_left','turn_right','turn_left_big','turn_right_big','look_level'),
     'shaft':('center','dig','settle','scan','side_gap','cap','pick')}
TH={'mine':.85,'site':.89,'shaft':.83}
def visual(img):
    ret=[]
    for block in (img[53:75,53:75],img[33:93,33:93:2],img[76:112:2,38:90:2]):
        rgb=block.astype(np.float32)
        r,g,b=rgb.transpose(2,0,1)
        grey=(np.ptp(rgb,axis=2)<17)
        ext=(b>r+14)&(b>g+5)&(b>90)|(r>213)&(g>213)&(b>213)|(g>r+9)&(g>b+14)&(g>50)
        ret.extend([*list(rgb.mean(axis=(0,1))/165),grey.mean(),ext.mean(),(ext.sum()>=10),rgb.std()/60])
    return ret
class Ground:
    def __init__(self):
        self.points=[];self.previous=None;self.blocked=0
    def observe(self,s,last):
        p=(s['x'],s['z'],s['y'])
        if s['sky'] and s['air']>=295 and abs(p[2]-round(p[2]))<.04:
            if not self.points or math.dist(p,self.points[-1])>1.5:self.points=(self.points+[p])[-60:]
        move=math.dist(self.previous[:2],p[:2]) if self.previous else 0.
        self.dy=abs(p[2]-self.previous[2]) if self.previous else 0.
        self.blocked=self.blocked+1 if last=='forward_jump' and move<.25 else 0
        self.previous=p;self.last=last
    def vector(self,s):
        pt=next((p for p in reversed(self.points) if p[2]>=66 and math.dist(p[:2],self.previous[:2])<=32),None)
        a=0.;dist=0.
        if pt:
            dist=math.dist(pt[:2],self.previous[:2])
            if dist>=1.4:a=(math.degrees(math.atan2(s['x']-pt[0],pt[1]-s['z']))-s['yaw']+180)%360-180
        return np.array([a/90,abs(a)/90,a>25,a< -25,a>40,a< -40,dist/20,self.dy>.02,self.last=='forward_jump',
                         self.blocked>=2,abs(s['pitch'])>12,s['pitch']/45,s['air']<295,s['sky'],abs(s['y']-round(s['y']))>.05],dtype='f')
class Context:
    def __init__(self):
        self.hist=[];self.start=None;self.prev=None;self.scans=0;self.digs=0
    def inputs(self,name,s,img,stairs=False):
        a=self.start or s;p=self.prev or s
        dy=s['y']-p['y'];pitch=s['pitch'];angle=math.radians(s['yaw'])
        u,v=s['x']%1,s['z']%1
        gap=min(((1-w) if vel>0 else w)/abs(vel) for w,vel in ((u,-math.sin(angle)),(v,math.cos(angle))) if abs(vel)>1e-4)
        x=[pitch/50.,abs(pitch)/50.,math.sin(angle*4),math.cos(angle*4),u,v,max(abs(u-.5),abs(v-.5)),
           abs(s['y']-round(s['y'])),dy,math.hypot(s['x']-p['x'],s['z']-p['z']),min(8,a['y']-s['y'])/4,
           s['sky'],s['light']/15,s['hand']=='wooden_pickaxe',s['wooden_pickaxe']>0,s['dirt']+s['cobblestone']>0,
           s['cobblestone']-p['cobblestone'],s['dirt']-p['dirt'],stairs,gap,self.digs/5,self.scans/8,
           self.scans>=8,abs(s['y']-round(s['y']))>.04,abs(pitch)<7.6,abs(pitch-60)<7.6,
           abs(pitch-45)<7.6,abs(pitch-30)<7.6,gap<.48,gap<.85,a['y']-s['y']>=2.95]
        for k in range(1,5):
            x.extend([len(self.hist)>=k and self.hist[-k]==op for op in ACT[name]])
        return np.asarray(x+visual(img),dtype='f')
    def update(self,s,op):
        if self.start is None:self.start=s.copy()
        self.hist=(self.hist+[op])[-4:];self.prev=s.copy()
        if op=='dig': self.digs+=1
        self.scans=self.scans+1 if op=='scan' else 0
class Ensemble:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as z:self.w=dict(z)
    def predict(self,k,x):
        w=self.w
        a=np.clip((x-w[k+'mean'])/w[k+'sd'],-5,5)
        a=np.broadcast_to(a,(w[k+'0'].shape[0],1,len(a)))
        for i in range(3):
            a=a@w[k+str(2*i)]+w[k+str(2*i+1)]
            if i<2:a=np.maximum(a,0)
        a=a[:,0];z=np.exp(a-a.max(1,keepdims=True));p=(z/z.sum(1,keepdims=True)).mean(0)
        return ACT[k][int(p.argmax())],float(p.max())
