"""V7. No teacher information or unexecuted suggestions enter this memory."""
from collections import deque
import numpy as np
from mc_rl.history import horizontal, ITEMS, MOVES
NAMES=('still','no_effect','attack_static','blocked','pitch_abs','pitch_net','yaw_abs','yaw_net',
       'camera_return','static_attack_pattern','move_pattern','equipment_pattern')+tuple('period_'+str(i) for i in range(1,7))
CAM={'look_level','look_up','look_down','turn_left','turn_right','turn_left_big','turn_right_big'}
def angle(a,b):return (b['yaw']-a['yaw']+180)%360-180
def changed(a,b):
    return any(a.get(k,0)!=b.get(k,0) for k in ITEMS+('hand','life','food','air'))
class CycleMemory:
    def __init__(self):
        self.w=deque(maxlen=12)
        self.still=self.no=self.hits=self.blocked=0
        self.period=0;self.kind=''
        self.x=np.zeros(len(NAMES),np.float32)
    def update(self,op,a,b):
        dx=horizontal(a,b);dy=abs(a['y']-b['y']);p=b['pitch']-a['pitch'];y=angle(a,b)
        stable=dx<.15 and dy<.25
        diff=changed(a,b)
        self.still=self.still+1 if stable else 0
        self.no=self.no+1 if not diff and dx<.3 and (dy<.25 or op in MOVES) else 0
        self.hits=self.hits+1 if op=='attack' and stable and not diff and abs(p)<2 and abs(y)<2 else 0
        self.blocked=self.blocked+1 if op in MOVES and dx<.15 and not diff else 0
        self.w.append((op,a,b,p,y,diff))
        self.kind='';self.period=0
        w=list(self.w);ops=[v[0] for v in w]
        if self.no>=6:
            for d in range(1,7):
                n=max(6,2*d)
                if self.no<n or len(w)<n or ops[-n:-d]!=ops[-n+d:]:continue
                u=w[-n:];start=u[0][1]
                if horizontal(start,b)>.29 or abs(start['y']-b['y'])>.35 or abs(start['pitch']-b['pitch'])>2 or abs(angle(start,b))>3:continue
                if any(horizontal(start,s)>.32 or abs(start['y']-s['y'])>1.5 for _,_,s,*_ in u):continue
                acts=set(ops[-n:])
                if acts<=CAM:self.kind='camera'
                elif self.hits>=n:self.kind='attack'
                elif acts& MOVES and acts<=MOVES|CAM|{'sneak'}:self.kind='blocked'
                elif all(x.startswith('equip_') for x in acts):self.kind='equip'
                if self.kind:self.period=d;break
        ps=[v[3] for v in w];ys=[v[4] for v in w]
        self.x=np.clip(np.array([self.still/32,self.no/32,self.hits/24,self.blocked/16,
            sum(map(abs,ps))/360,sum(ps)/180,sum(map(abs,ys))/720,sum(ys)/360]+
            [float(self.kind==k) for k in ('camera','attack','blocked','equip')]+
            [float(self.period==i) for i in range(1,7)],np.float32),-1,1)
    def vector(self):return self.x.copy()
def encode(t):
    h=CycleMemory();x=[];events=[]
    for i,(a,b) in enumerate(zip(t,t[1:]),1):
        x.append(h.vector())
        h.update(b['macro'],a,b)
        if h.kind:events.append((i,h.kind,h.period))
    return np.stack(x),events
