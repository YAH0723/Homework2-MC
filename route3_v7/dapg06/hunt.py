"""Hunt from public RGB, inventory and odometry. No entity data or teacher access."""
import math
import numpy as np
from tracking import relative,turn15,reverses,sight_pixel
from landmarks import project

def pig_mask(img):
    r,g,b=img.astype(np.int16).transpose(2,0,1)
    # Pink body colors under sun or shadow. Exclude the yellow tint of granite.
    return (r>65)&(g>29)&(r-g>22)&(r>1.31*g)&(r<2.32*g)&(abs(g-b)<=6)&(r-b>21)

def find_target(img,prob,depth,s,lock):
    mask=pig_mask(img)
    yy,xx=np.mgrid[0:32,0:32]
    mass=mask.reshape(32,4,32,4).sum((1,3))
    pads=np.pad(mass,1)
    count=sum(pads[i:i+32,j:j+32] for i in range(3) for j in range(3))
    prior=np.zeros_like(prob)
    if lock is not None:
        a,d=relative(s,lock)
        if d>.5 and abs(a)<70:prior=.25*np.minimum(1.,abs(xx*4+2-sight_pixel(a))/26)
    # Score distinct colored regions with the network at the region itself.
    # Do not force them to be close to the globally highest network peak.
    score=prob+.13*np.minimum(1,count/16)-prior-.001*abs(xx-15.5)
    valid=(count>=5)&(prob>.40)
    if valid.any():
        iy,ix=np.unravel_index(np.where(valid,score,-1).argmax(),score.shape)
        y,x=np.where(mask)
        region=(abs(x-(ix*4+2))<17)&(abs(y-(iy*4+2))<17)
        n=int(region.sum())
        u,v=float(np.median(x[region])),float(np.median(y[region]))
        dist=float(depth[iy,ix])
        if n<18:dist=max(4.3,dist)
        if n>=85:dist=min(2.85,dist)
        if n>=230:dist=min(1.95,dist)
        centered=bool(mask[61:67,61:67].sum()>=5 and abs(u-64)<19 and abs(v-64)<19)
        return (float(prob[iy,ix]),(u-2)/4,(v-2)/4,dist),n,centered,'pink'
    # Other livestock need a supported peak and a contrasting coat. In
    # particular a high grass/stone response alone must not trigger a strike.
    iy,ix=np.unravel_index((prob-prior).argmax(),prob.shape)
    patch=img[max(0,iy*4-5):iy*4+10,max(0,ix*4-5):ix*4+10].astype(int)
    gray=np.ptp(patch,axis=2)<24
    level=patch.mean(2)
    coat=((gray&(level>166)).sum()>=7 or ((gray&(level<58)).sum()>=16 and (gray&(level>121)).sum()>=5))
    context=img[40:96]
    pasture=((context[:,:,1].astype(int)>context[:,:,2].astype(int)+16)&(context[:,:,1]>.83*context[:,:,0])).mean()>.14
    return (float(prob[iy,ix]),float(ix),float(iy),float(depth[iy,ix])),0,False,'coat' if coat and pasture else 'none'

def evidence(b):
    score,col,row,d=b.sighting
    if b.cue=='pink':
        return (score>=.78 or (score>=.60 and b.pink>=13) or
                (b.pink>=44 and score>=.50))
    return b.cue=='coat' and score>=.945

def update(b,s):
    t=s['ticks'];score,col,row,d=b.sighting
    ok=evidence(b)
    candidate=project(s,col*4+2,row*4+2,d)
    consistent=(b.candidate and t-b.candidate[0]<=48 and b.candidate[1]==b.cue and
                math.hypot(candidate[0]-b.candidate[2][0],candidate[1]-b.candidate[2][1])<=4)
    if ok:
        b.matches=b.matches+1 if consistent else 1
        b.candidate=(t,b.cue,candidate)
    else:b.matches=0
    rock=b.day.scan_note
    engaged=b.probe is not None or b.day.tunnel is not None or (rock and (rock[0]>.8 or rock[1]>.55))
    close=d<=3.65 and ok
    take=ok and d<=12 and abs(s['pitch'])<57 and (b.cue=='pink' or b.matches>=2)
    if (not b.chasing and take and t<b.deadline-540 and (t>=b.rearm or (close and b.last_exit=='lost'))
        and (not engaged or (close and b.probe is None and b.cue=='pink'))):
        b.chasing=True;b.chase_start=t;b.misses=0;b.last_chase='acquire'
        b.heading=s['yaw'];b.resume=0;b.animal_kind=b.cue;b.sweep=0
        b.day.queue.clear();b.day.tunnel=None;b.bail=[]
    if not b.chasing:return False
    # Retain a target with weaker evidence, never replace a pig with a background peak.
    track=(b.cue==b.animal_kind and (ok or (b.cue=='pink' and score>=.44 and b.pink>=6)
                                        or (b.cue=='coat' and score>=.83)))
    b.misses=0 if track else b.misses+1
    if track and not b.pickup:
        b.animal_fix=candidate;b.last_seen=t
        b.last_view=(4*col+2-63.5,4*row+2-63.5,d)
    if not b.pickup and (t-b.chase_start>520 or b.misses>=10 or b.hit_run>=10):
        b.finish(t,'lost',56)
        return False
    return True

def chase(b,s):
    sc,col,row,d=b.sighting
    hist=b.history;pitch=s['pitch']
    if s['hand']!='wooden_sword':return 'equip_sword','draw_sword'
    a,dist=relative(s,b.animal_fix) if b.animal_fix else (0,3)
    if b.pickup:
        if abs(a)>24 and b.pickup>=3:return turn15(a),'loot_face'
        return 'forward','pickup'
    if b.misses:
        u,v,last_d=b.last_view
        # Keep the last bearing through grass occlusions. Reacquire by looking
        # around or backing up instead of running several blocks past a close pig.
        if b.misses<=2 and abs(a)>18 and dist>.9:return turn15(a),'recover_target'
        if b.misses==1 and dist>2.3 and abs(a)<18 and abs(pitch)<25 and not b.wet:
            return 'forward','recover_target'
        if b.misses<=2 and last_d<2.5 and dist<1.6:return 'back','recover_target'
        if abs(pitch)>23:return 'look_level','recover_target'
        if b.misses==3 and b.hit_run and abs(a)<30 and dist>1.2 and not b.wet:
            return 'forward','check_drop'
        if b.misses==5 and pitch<12:return 'look_down','recover_target'
        return turn15(b.last_side if b.misses<=5 else -b.last_side),'recover_target'
    u,v,d=b.last_view
    if abs(u)>3:b.last_side=u
    if b.wet:return 'back','bank_detour'
    near=d<=2.96
    tol=4.5 if d>2.35 else 6.5 if d>1.65 else 9
    aligned=abs(u)<=tol and abs(v)<=tol+1
    if b.cue=='pink':
        hit=(b.pink_center and (near or b.pink>=53)) or (aligned and near and b.pink>=24 and sc>=.62)
    else:hit=b.cue=='coat' and aligned and near and sc>=.90
    if hit:return 'attack','strike'
    # Look back to the horizon after crafting, including when a distant pig
    # remains visible near the top of the downward-facing view.
    if not near and abs(pitch)>24 and (pitch*v<=0 or abs(v)<13):return 'look_level','face_path'
    if abs(u)>35 and not near and not b.hit_run:return turn15(u)+'_big','aim'
    op=turn15(u) if abs(u)>=abs(v)*.88 else ('look_down' if v>0 else 'look_up')
    if op.startswith('look') and abs(pitch)>=62:op='look_level'
    bounce=reverses(hist,op)
    if near and not aligned:
        if bounce and b.aim_run>=2:return ('back' if d<2.05 else 'forward'),'reposition'
        return op,'aim'
    if abs(u)>8 and not bounce and b.aim_run<3:return turn15(u),'aim'
    if abs(u)>21 and b.aim_run>=3:return 'back','reposition'
    if d<1.7 and aligned:return 'back','reposition'
    if b.day.still>=1:return 'forward_jump','pursue'
    return 'forward','pursue'
