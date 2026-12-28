"""Short RGB tracks and foraging decisions. No entity IDs, map or seed."""
import math
from collections import deque
import numpy as np
from tracking import relative,turn15
from landmarks import project,wrap,landscape

def bark(img,sight):
    _,col,row,d=sight
    u,v=int(4*col+2),int(4*row+2)
    p=img[max(0,v-13):v+14,max(0,u-13):u+14].astype(np.int16)
    if min(p.shape[:2])<23:return False
    r,g,b=p.transpose(2,0,1)
    neutral=np.ptp(p,axis=2)<10
    pale=neutral&(g>=86)
    # A straight, continuous pale trunk can contain a few sunlit pixels.
    column=(pale.sum(0)>=12).sum()
    if (5<=column<=17 and (pale.sum(1)>=6).sum()>=13 and
            (pale&(g>220)).sum()<3 and (neutral&(g<70)).sum()>=5):
        return True
    gray=pale[4:23,4:23]
    # Narrow vertical gray face with shadows and dark flecks. Exclude
    # bright wool, white feathers, a beak and the broken patches of a cow.
    if gray.sum()<80 or (gray.sum(1)>=6).sum()<8 or (gray.sum(0)>=6).sum()<7:return False
    if (pale&(g>201)).sum()>6 or ((r>87)&(r>1.16*g)&(g>60)&(g>1.8*b)).sum()>=4:return False
    return bool((neutral&(g<57)).sum()>=6 or (pale.sum(1)>=5).sum()>=16)

def white_body(img,sight):
    _,c,r,d=sight
    u,v=int(4*c+2),int(4*r+2)
    p=img[max(0,v-9):v+10,max(0,u-9):u+10]
    return bool(((np.ptp(p,axis=2)<19)&(p[:,:,1]>137)).sum()>=16)

class Track:
    def __init__(self):
        self.velocity=(0.,0.);self.origin=None;self.time=-1000
        self.after=None;self.bird_until=-1;self.stale=0
        self.caution=[];self.wool_until=-1
    def classify(self,b,img,risk):
        t=b.pose['ticks']
        sc,x,y,d=b.sighting
        u,v=int(4*x+2),int(4*y+2)
        p=img[max(0,v-15):v+16,max(0,u-15):u+16].astype(int)
        grey=np.ptp(p,axis=2)<15
        white=grey&(p[:,:,1]>138)
        wool=(white.sum()>=125 and (white&(p[:,:,1]>225)).sum()>=5)
        # Large white body surrounding the muzzle. Keep a sheep under a
        # single track when the pink detector sees its face in close-up.
        if b.cue=='pink' and wool and d<4:
            b.cue='coat';b.pink=0;b.pink_center=False
            self.wool_until=t+48
            if b.chasing and b.animal_kind=='pink':b.animal_kind='coat'
        if b.cue!='coat':return b.cue
        pt=project(b.pose,u,v,d)
        self.caution=[(q,end) for q,end in self.caution if end>t]
        if wool:self.wool_until=t+40
        if t<=self.wool_until and b.chasing and b.animal_kind=='coat' and self.accept(pt,t,True):
            return 'coat'
        # Delay attacking small grey silhouettes. Carry the veto across
        # pose changes and detector dropouts, anchored to the sighting.
        small_gray=(d<3.25 and 40<=white.sum()<=115 and
                    (white&(p[:,:,1]>225)).sum()==0 and (white.sum(1)>=4).sum()<=15)
        suspect=(risk or small_gray) and not wool
        if suspect:self.caution=self.caution[-7:]+[(pt,t+128)]
        if any(math.dist(pt,q)<3.4 for q,end in self.caution):return 'uncertain_gray'
        return b.cue
    def predict(self,t):
        if self.origin is None:return
        dt=min(3,max(0,t-self.time)/8)
        return tuple(x+dt*v for x,v in zip(self.origin,self.velocity))
    def accept(self,pt,t,recent):
        if self.origin is None:return True
        dt=max(1,(t-self.time)/8)
        return math.dist(pt,self.predict(t))<=min(6.,(3.25 if recent else 2.5)+.6*dt)
    def remember(self,pt,t):
        dt=(t-self.time)/8
        if self.origin is not None and 0<dt<=4:
            self.velocity=tuple(.5*v+.5*max(-.95,min(.95,(y-x)/dt))
                                for x,y,v in zip(self.origin,pt,self.velocity))
        else:self.velocity=(0.,0.)
        self.time=t;self.origin=pt
    def candidate(self,b,img):
        if b.cue=='coat' and bark(img,b.sighting):return 'bark'
        if not b.chasing:return b.cue
        t=b.pose['ticks']
        score,x,y,d=b.sighting
        pt=project(b.pose,x*4+2,y*4+2,d)
        close=self.accept(pt,t,t-b.last_attack<=40)
        if b.cue in ('bird','coat') and not close:return 'other'
        if b.cue=='bird':self.bird_until=t+56
        if b.cue=='coat' and b.animal_kind=='bird' and t<=self.bird_until and white_body(img,b.sighting):
            return 'bird'
        if b.cue=='bird' and b.animal_kind=='coat' and close:
            b.animal_kind='bird'
        return b.cue

class Forage:
    def __init__(self):
        self.past=deque(maxlen=74);self.next=0;self.scan=[]
        self.goal=None;self.end=0;self.old=[]
    def choose(self,b,s,img,phase):
        t=s['ticks']
        if (phase!='torch' or not s['wooden_sword'] or b.first_meat is not None
                or t>=b.deadline-780 or s['coal'] or s['torch'] or b.chasing):
            self.goal=None;self.scan=[];return
        self.past.append((s['x'],s['z'],s['sky']))
        if (b.probe or b.trial or b.bail or b.day.queue or b.swimming or b.wet or b.cactus
                or b.drop or b.deep or b.falling or b.avoid or b.danger or b.took_hit
                or b.climb_goal or b.return_until>t or b.field.rescue.pit or b.resume or
                b.detour or b.sweep or b.reason or b.mining_start is None or
                b.cue in ('coat','bird','pink') or t<b.rearm or s['life']<10 or s['air']<298
                or b.ore_track.aim is not None or b.day.scan_note and b.day.scan_note[0]>.60):
            self.scan=[];self.goal=None;return
        if not self.scan and self.goal is None:
            if t<self.next or len(self.past)<65 or sum(q[2] for q in self.past)>26:return
            if math.hypot(s['x']-self.past[0][0],s['z']-self.past[0][1])>26:return
            self.next=t+420
        if abs(s['pitch'])>8:
            if not self.scan:self.next=t+8
            return 'look_level','forage_level'
        if self.goal is None:
            sand,land=landscape(img)
            r,g,bl=img[15:62,38:90].astype(np.int16).transpose(2,0,1)
            sky=((bl>r+26)&(bl>g+10)&(bl>147)).mean()
            score=sky*3+land-.0003*sand-.5*sum(abs(wrap(s['yaw']-a))<38 for a in self.old)
            self.scan.append((score,s['yaw']))
            if len(self.scan)<6:return 'turn_right_big','forage_scan'
            score,direction=max(self.scan)
            self.scan=[]
            if score<.05:return
            self.goal=direction;self.old=(self.old+[direction])[-2:];self.end=t+166
        if t>=self.end or b.blocked>=3 or landscape(img)[0]>2200:
            self.goal=None;return
        a=wrap(self.goal-s['yaw'])
        if abs(a)>26:return turn15(a)+('_big' if abs(a)>42 else ''),'forage_align'
        return ('forward_jump' if b.blocked else 'forward'),'forage_walk'
