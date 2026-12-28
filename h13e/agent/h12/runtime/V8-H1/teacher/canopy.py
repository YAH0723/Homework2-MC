"""Check suspected bark from two views. Uses only RGB and estimated positions."""
from collections import deque
import math
import numpy as np
from landmarks import project

LOOK={'look_level','look_up','look_down','turn_left','turn_right'}
def repeating(seq):
    # Require four complete cycles containing a change of direction.
    for length in (2,3,4,5):
        unit=seq[-length:]
        if len(seq)>=4*length and len(set(unit))>=2 and seq[-4*length:]==unit*4:
            return True
    return False

def birch_shape(img,hit):
    _,cx,cy,d=hit
    x,y=int(cx*4+2),int(cy*4+2)
    if not (14<=x<=113 and 24<=y<=108 and 1.5<=d<=8):return False
    p=img[y-22:y+17,x-13:x+14].astype(np.int16)
    r,g,b=p.transpose(2,0,1)
    neutral=np.ptp(p,axis=2)<16
    white=neutral&(g>80)
    roi=white[13:32,4:23]
    if roi.sum()<14 or (roi&(g[13:32,4:23]>218)).sum()>=4:return False
    # Trace connected columns upward to the canopy and downward to the turf.
    cols=np.flatnonzero(roi.sum(0)>=3)+4
    if len(cols)<3:return False
    segments=np.split(cols,np.flatnonzero(np.diff(cols)>1)+1)
    cols=min(segments,key=lambda a:abs(np.mean(a)-13))
    if len(cols)<3 or abs(np.mean(cols)-13)>6:return False
    mask=white[12:33,cols]
    top=12+mask.argmax(0);bottom=32-mask[::-1].argmax(0)
    green=(g>r+5)&(g>b+9)
    skyward=green[top[None,:]-np.arange(1,9)[:,None],cols]
    foliage=skyward.mean()>.39 and (skyward[:3].sum(0)>0).mean()>.55
    foot=green[bottom[None,:]+np.arange(1,5)[:,None],cols]
    # Wide ground contact, no dark gap beneath the body.
    base=foot.mean()>.55 and (foot[:2].sum(0)>0).mean()>.6
    dark=(neutral&(g<74))[12:33,cols]
    vertical=(bottom-top+1).mean()>=len(cols)*1.08
    flat=mask.sum()/(bottom-top+1).sum()>.79 and np.std(bottom)<2.4
    return bool(foliage and base and (vertical or flat or dark.sum()>=4))

class Review:
    def __init__(self):
        self.bans=[];self.aborts=0;self.next_side=0
        self.clear()
    def clear(self):
        self.history=deque(maxlen=20)
        self.pending=None;self.still=[];self.sidetrack=False
    def observe(self,b,s,r,m):
        if (not b.chasing or b.hit_run or b.pickup or b.misses or not b.animal_fix
                or m not in LOOK or math.hypot(r['x']-s['x'],r['z']-s['z'])>.1):
            self.history.clear();return
        self.history.append((m,(r['x'],r['z'],r['y']),b.animal_fix))
    def loop(self,point):
        h=list(self.history)
        for size in (8,12,16,20):
            if len(h)<size:break
            tail=h[-size:]
            if (repeating([e[0] for e in tail]) and
                all(math.dist(q,point)<.65 and math.dist(pos,tail[-1][1])<.2 for _,pos,q in tail)):
                return True
        return False
    def reject(self,b,p,why):
        t=b.pose['ticks']
        self.bans=self.bans[-9:]+[(p,t+640,b.cue)]
        self.aborts+=1
        b.finish(t,why,32)
        b.mem.forget('animal');b.recheck=None;b.resume=0;b.sweep=0
        b.cue='blocked';b.detour=['turn_right_big']
        b.field.frontier.request(t)
    def check(self,b,img):
        s=b.pose;t=s['ticks'];score,x,y,d=b.sighting
        pt=project(s,4*x+2,4*y+2,d)
        self.sidetrack=False
        self.bans=[r for r in self.bans if r[1]>t]
        if b.cue not in ('pink','coat','bird'):return
        if b.hit_run or b.pickup:return
        if not b.chasing and any(kind==b.cue and math.dist(pt,q)<2.1 for q,_,kind in self.bans):
            b.cue='blocked';return
        if not b.chasing or b.animal_kind!=b.cue:return
        if self.loop(pt):
            self.reject(b,pt,'aim_cycle');return
        if b.cue!='coat' or t<=b.prey.wool_until:return
        shape=birch_shape(img,b.sighting)
        if self.pending:
            origin,old,until=self.pending
            self.pending=None
            if (t<=until and math.dist(origin,(s['x'],s['z']))>=.24 and
                math.dist(pt,old)<.86 and shape):
                self.reject(b,pt,'birch_confirmed');return
        if not shape or score<.84:
            self.still=[];return
        if self.still and (math.dist(self.still[0][1],pt)>.55 or t-self.still[-1][0]>24):self.still=[]
        self.still.append((t,pt))
        if len(self.still)>=4 and t>=self.next_side and b.stable and not b.took_hit:
            self.sidetrack=True
    def shift(self,b,s,img):
        if not self.sidetrack or b.hit_run or b.pickup or b.misses or b.wet or b.falling:return
        from rim import rim,walkable_center
        if rim(img,s['pitch']) or not walkable_center(img,s['pitch']):return
        # One cautious strafe. Recheck the estimated world position after braking.
        p=img[84:118].astype(int)
        r,g,bl=p.transpose(2,0,1)
        grass=(g>r*.82)&(g>bl+10)&(g>42)
        quality,side=max((grass[:,lo:lo+30].mean(),key) for lo,key in [(12,'left'),(86,'right')])
        if quality<.50:return
        self.pending=((s['x'],s['z']),b.animal_fix,s['ticks']+32)
        self.still=[];self.next_side=s['ticks']+160
        return side

