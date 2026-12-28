"""Hunt from public RGB, inventory and odometry. No entity data or teacher access."""
import math
import numpy as np
from tracking import relative,turn15,reverses,sight_pixel
from landmarks import project

def pig_mask(img):
    r,g,b=img.astype(np.int16).transpose(2,0,1)
    # Pink body colors under sun or shadow. Exclude the yellow tint of granite.
    return (r>65)&(g>29)&(r-g>22)&(r>1.31*g)&(r<2.32*g)&(abs(g-b)<=6)&(r-b>21)

def scout_pig(img,pitch):
    # A tiny lateral silhouette may fall outside a reliable network peak.
    # Only propose a view change. Color alone never enables pursuit or attack.
    if abs(pitch)>27:return None
    r,g,b=img.astype(np.int16).transpose(2,0,1)
    m=pig_mask(img)&(r>=92)&(r-g>=35)&(abs(g-b)<=5)
    grass=(g>b+17)&(g>r*.8)&(g>40)
    sky=(b>134)&(b>r+24)&(b>g+9)
    if grass[52:112].mean()<.13 or sky[:70].sum()<130:return None
    y,x=np.where(m)
    if len(x)<5:return None
    hist=np.convolve(m[32:96].sum(0),np.ones(15),mode='same')
    col=int(hist.argmax())
    sel=(abs(x-col)<=8)&(y>=32)&(y<96)
    if sel.sum()<5:return None
    u=float(np.median(x[sel]));v=float(np.median(y[sel]))
    if abs(u-64)<12 or np.ptp(x[sel])<2 or np.ptp(y[sel])>13:return None
    return u,v,int(sel.sum())

def pink_target(img,prob,depth,s,lock):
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
    # A close pig can leave the network's central receptive field in one step.
    # An existing lock can be extended by a dense side patch, never acquired by it.
    if lock is not None and not valid.any() and count.max()>=36:
        iy,ix=np.unravel_index(count.argmax(),count.shape)
        y,x=np.where(mask)
        sel=(abs(x-(4*ix+2))<22)&(abs(y-(4*iy+2))<22)
        if sel.sum()>=45:
            return (.48,(float(np.median(x[sel]))-2)/4,(float(np.median(y[sel]))-2)/4,2.2),int(sel.sum()),False,'pink'
    if valid.any():
        iy,ix=np.unravel_index(np.where(valid,score,-1).argmax(),score.shape)
        y,x=np.where(mask)
        region=(abs(x-(ix*4+2))<17)&(abs(y-(iy*4+2))<17)
        n=int(region.sum())
        u,v=float(np.median(x[region])),float(np.median(y[region]))
        dist=float(depth[iy,ix])
        if n<18:dist=max(4.3,dist)
        if n>=85:dist=min(2.85,dist)
        if n<60 and not mask[61:67,61:67].any():dist=max(3.05,dist)
        if n>=230:dist=min(1.95,dist)
        centered=bool(mask[61:67,61:67].sum()>=5 and abs(u-64)<19 and abs(v-64)<19)
        return (float(prob[iy,ix]),(u-2)/4,(v-2)/4,dist),n,centered,'pink'
    return None

def find_target(img,prob,depth,s,lock,kind=None):
    """Compare local peaks. Keep cues separate while a target is locked."""
    pink=pink_target(img,prob,depth,s,lock)
    if kind=='pink' and pink:return pink
    ranks=[]
    if pink and kind not in ('coat','bird'):
        (p,x,y,d),n,_,_=pink
        ranks.append((p+.10*min(1,n/28)-.026*d-.002*abs(4*x-62),pink))
    # Check several peaks, including peripheral ones, instead of just the global max.
    grid=prob.copy()
    expected=None
    if lock is not None:
        angle,distance=relative(s,lock)
        if distance>.5 and abs(angle)<68:expected=sight_pixel(angle)
    for _ in range(4):
        iy,ix=np.unravel_index(grid.argmax(),grid.shape)
        score=float(prob[iy,ix])
        if grid[iy,ix]<(.70 if lock else .78):break
        grid[max(0,iy-3):iy+4,max(0,ix-3):ix+4]=0
        u,v=4*ix+2,4*iy+2
        if not 12<=v<114:continue
        d=float(depth[iy,ix])
        if not .65<d<=12:continue
        patch=img[max(0,v-8):v+9,max(0,u-8):u+9].astype(np.int16)
        level=patch.mean(2)
        neutral=np.ptp(patch,axis=2)<29
        bright=(neutral&(level>154)).sum()
        dark=(neutral&(level<75)).sum()
        r,g,b=patch.transpose(2,0,1)
        brown=((r>g+7)&(g>b+2)&(r<152)&(b>18)).sum()
        red=((r>110)&(r>1.8*g)&(r>1.8*b)).sum()
        contrast=np.percentile(level,95)-np.percentile(level,5)
        coat=(bright>=6 and (dark>=3 or brown>=6 or red>=2 or contrast>72))
        spotted=(dark>=9 and (neutral&(level>105)).sum()>=5 and contrast>=60)
        aligned_lock=expected is not None and kind=='coat' and abs(u-expected)<16 and score>=.90
        if not (coat or spotted or score>.975 and contrast>62 or aligned_lock):continue
        # A high-contrast peak may be a table or a cliff. Require confirmation
        # across frames before chasing, and veto our own table in joint.detect.
        if not lock and d>7 and score<.90:continue
        rank=score-.026*d-.002*abs(u-64)
        if expected is not None:
            rank-=min(.50,.015*abs(u-expected))
            rank-=min(.55,.085*math.dist(project(s,u,v,d),lock))
        ranks.append((rank,((score,float(ix),float(iy),d),0,False,'coat')))
    if ranks:return max(ranks,key=lambda r:r[0])[1]
    iy,ix=np.unravel_index(prob.argmax(),prob.shape)
    return (float(prob[iy,ix]),float(ix),float(iy),float(depth[iy,ix])),0,False,'none'


def gray_risk(img,sight):
    _,x,y,d=sight
    if d>3.35:return False
    u,v=int(4*x+2),int(4*y+2)
    p=img[max(0,v-13):v+14,max(0,u-13):u+14].astype(np.int16)
    r,g,b=p.transpose(2,0,1);lum=p.mean(2)
    n=np.ptp(p,axis=2)<25
    brown=(r>g+7)&(g>b+2)&(r<148)
    return bool(n.sum()<140 and (n&(lum>165)).sum()<38 and brown.sum()<90 and (n&(lum<68)).sum()<95)

def small_bird(img):
    # At range the red wattle can occupy one pixel. A single weak match
    # is only a tracking hint, never sufficient to equip or strike.
    r,g,b=img.astype(np.int16).transpose(2,0,1)
    ys,xs=np.where((r>=78)&(r<185)&(g<15)&(b<15))
    if not 0<len(xs)<=5:return
    best=None
    for y,x in zip(ys,xs):
        if not (6<=x<122 and 24<=y<113):continue
        patch=img[y-5:y+4,x-5:x+6]
        white=(np.ptp(patch,axis=2)<16)&(patch[:,:,1]>123)
        n=int(white.sum())
        if not 2<=n<=38 or not white[:6,2:9].any():continue
        if not best or n>best[0]:best=(n,x,y)
    if best:
        n,x,y=best
        return (.89,float((x-2)/4),float((y-3)/4),float(np.clip(16/math.sqrt(n),3.1,9.)))

def bird(img):
    r,g,b=img.astype(np.int16).transpose(2,0,1)
    red=(r>85)&(r>1.95*g)&(r>2.3*b)&(b<55)
    if red.sum()<2:return
    white=(r>145)&(abs(r-b)<15)&(abs(r-g)<15)
    gold=(r>87)&(r>1.16*g)&(g>60)&(g>1.8*b)
    def win(x):
        a=np.pad(x,((7,6),(7,6))).cumsum(0).cumsum(1)
        return a[13:,13:]-a[:-13,13:]-a[13:,:-13]+a[:-13,:-13]
    w,m,k=map(win,(white,red,gold))
    score=np.minimum(100,w)*np.minimum(m,24)*np.minimum(k,22)
    score[(w<12)|(m<2)|(k<2)]=0
    score[:15]=0;score[113:]=0
    y,x=np.unravel_index(score.argmax(),score.shape)
    if score[y,x]<165:return
    return (.965,float((x-2)/4),float((y-2)/4),float(np.clip(21/math.sqrt(w[y,x]),1.5,6)))

def evidence(b):
    score,col,row,d=b.sighting
    if b.cue=='pink':
        return ((score>=.78 and (b.pink>=8 or score>=.92)) or (score>=.60 and b.pink>=13) or
                (b.pink>=44 and score>=.50))
    return b.cue in ('coat','bird') and score>=.95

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
    engaged=b.probe is not None or b.day.tunnel is not None or b.ore_track.aim is not None or (rock and rock[0]>.8)
    close=d<=3.65 and ok
    take=ok and d<=12 and abs(s['pitch'])<57 and (b.cue=='pink' or b.matches>=2)
    if (not b.chasing and take and t<b.deadline-540 and (t>=b.rearm or (close and b.last_exit=='lost'))
        and (not engaged or (close and b.day.tunnel is None and (b.probe is None or (s['sky'] and b.cue in ('pink','bird')))))):
        b.chasing=True;b.chase_start=t;b.misses=0;b.last_chase='acquire'
        b.heading=s['yaw'];b.resume=0;b.animal_kind=b.cue;b.sweep=0
        if b.cue=='bird':b.prey.bird_until=t+64
        b.side_rate=0.;b.last_bearing=None;b.last_seen=-999
        b.day.queue.clear();b.day.tunnel=None;b.bail=[];b.probe=None
    if not b.chasing:return False
    # Retain a target with weaker evidence, never replace a pig with a background peak.
    track=(b.cue==b.animal_kind and (ok or (b.cue=='pink' and score>=.44 and b.pink>=6)
                                        or (b.cue in ('coat','bird') and score>=.76 and (consistent or score>=.90))))
    b.misses=0 if track else b.misses+1
    if track and not b.pickup:
        # A stationary peak that doesn't move after two swings AND a blocked
        # advance is probably terrain or an inaccessible target.
        if (b.hit_run>=2 and b.history[-3:]==['attack','attack','forward']
                and b.moved<.15 and b.animal_fix and math.dist(candidate,b.animal_fix)<.28
                and abs(b.last_view[0]-(4*col+2-63.5))<2
                and abs(b.last_view[1]-(4*row+2-63.5))<2):
            b.rim_blocks=[(pt,end) for pt,end in b.rim_blocks if end>t][-3:]+[(candidate,t+240)]
            b.finish(t,'blocked',64)
            b.mem.forget('animal')
            return False
        b.prey.remember(candidate,t)
        b.animal_fix=candidate
        bearing=s['yaw']+math.degrees(math.atan2(4*col+2-63.5,31.))
        if b.last_bearing is not None and 0<t-b.last_seen<=24:
            rate=((bearing-b.last_bearing+180)%360-180)*8/(t-b.last_seen)
            b.side_rate=.58*np.clip(rate,-23.,23.)+.42*b.side_rate
        else:b.side_rate=0.
        b.last_seen=t;b.last_bearing=bearing
        b.last_view=(4*col+2-63.5,4*row+2-63.5,d)
    if b.hit_run>=2 and b.prey.after and track and not b.pickup:
        same=math.dist(candidate,b.prey.after)<.48
        b.prey.stale=b.prey.stale+1 if same else 0
        if b.prey.stale>=4 and b.hit_run>=3:
            b.rim_blocks=b.rim_blocks[-3:]+[(candidate,t+320)]
            b.finish(t,'static',96);b.mem.forget('animal')
            return False
    if b.hit_run>=9 and not b.pickup:
        b.finish(t,'stalled',132)
        b.mem.forget('animal')
        return False
    if not b.pickup and (t-b.chase_start>(640 if b.hit_run else 360) or b.misses>=(18 if b.hit_run else 9)):
        b.finish(t,'lost',56)
        return False
    return True

def chase(b,s):
    sc,col,row,d=b.sighting
    hist=b.history;pitch=s['pitch']
    if s['hand']!='wooden_sword':return 'equip_sword','draw_sword'
    a,dist=relative(s,b.animal_fix) if b.animal_fix else (0,3)
    if b.pickup:
        if abs(a)>24 and dist>1.:return turn15(a),'loot_face'
        if dist<.9 or b.wet:return 'sneak','loot_wait'
        return 'forward','pickup'
    if b.misses:
        u,v,last_d=b.last_view
        if b.hit_run and b.animal_kind in ('coat','bird') and not b.wet and s['ticks']-b.last_attack<=152:
            # A swing is not a kill. Sweep around the escape bearing until
            # XP / inventory confirms a pickup, avoiding a turn to the hit site.
            if abs(pitch)>27:return 'look_level','trail_level'
            pt=b.prey.predict(s['ticks']+8)
            az,span=relative(s,pt) if pt else (a,dist)
            direction=b.side_rate if abs(b.side_rate)>4 else b.last_side
            if b.misses<=3 and 16<abs(az)<105 and span>1:
                return turn15(az)+('_big' if abs(az)>49 else ''),'trail_turn'
            if b.misses<=2 and abs(az)<=20 and span>2.2:return 'forward','trail_follow'
            if b.misses in (3,10) and last_d<2.6:return 'back','trail_widen'
            return turn15(direction if b.misses<=5 or b.misses>=15 else -direction),'trail_scan'
        if b.hit_run and not b.wet and s['ticks']-b.last_attack<=128:
            if b.misses<=3:
                pt=b.prey.predict(s['ticks']+8)
                az,span=relative(s,pt) if pt else (a,dist)
                if abs(az)>20 and span>1.1:return turn15(az)+('_big' if abs(az)>46 else ''),'lead_target'
                if span>1.2 and abs(pitch)<40:return 'forward','follow_hit'
            if 4<=b.misses<=8 and b.prey.after:
                az,span=relative(s,b.prey.after)
                if span>1.1 and abs(az)>25:return turn15(az)+('_big' if abs(az)>45 else ''),'loot_face'
                if span>1.1:return 'forward','check_drop'
                if b.misses==4:return 'sneak','loot_wait'
                if pitch<25:return 'look_down','loot_scan'
                return turn15(b.last_side),'loot_scan'
        # Keep the last bearing through grass occlusions. Reacquire by looking
        # around or backing up instead of running several blocks past a close pig.
        if b.misses==1 and abs(u)>24 and abs(b.side_rate)>6 and b.side_rate*u>0:
            return turn15(u)+'_big','intercept'
        if b.misses<=2 and abs(a)>18 and dist>.9:return turn15(a),'recover_target'
        if b.misses==1 and b.hit_run>=2 and abs(a)<24 and dist>1.1 and not b.wet:return 'forward','check_drop'
        if b.misses==1 and dist>2.3 and abs(a)<18 and abs(pitch)<25 and not b.wet:
            return 'forward','recover_target'
        if b.misses<=2 and last_d<2.5 and dist<1.6:return 'back','recover_target'
        if abs(pitch)>23:return 'look_level','recover_target'
        if b.misses==3 and b.hit_run and abs(a)<30 and dist>1.2 and not b.wet:
            return 'forward','check_drop'
        if b.misses==5 and v<-10 and pitch>-24:return 'look_up','recover_target'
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
    elif b.cue=='coat' and s['ticks']<=getattr(b.prey,'wool_until',-1):
        hit=near and abs(u)<=9 and abs(v)<=12 and sc>=.76 and b.chasing
    elif b.cue=='bird':
        hit=aligned and near and sc>=.76 and b.chasing
    else:hit=b.cue=='coat' and aligned and near and sc>=.84 and b.chasing
    if hit:
        if b.cue=='pink' and d>2.42 and b.pink<98 and abs(u)<8:
            if b.day.still and abs(pitch)<32:return 'forward_jump','close_gap'
            return 'forward','close_gap'
        if b.cue=='pink' and hist[-1:]==['attack'] and d>2.2:
            if abs(v)>5 and -25<pitch<45:return ('look_down' if v>0 else 'look_up'),'refine'
            return 'forward','follow_hit'
        # A colored patch grazing the reticle is not sufficient evidence of
        # contact. Do not repeatedly swing at an unchanged silhouette.
        if hist[-2:]==['attack','attack'] or (hist[-1:]==['attack'] and d>=2.85):
            if abs(u)>4.2 and abs(u)>=abs(v):return turn15(u),'refine'
            if abs(v)>4.2 and -28<pitch<48:return ('look_down' if v>0 else 'look_up'),'refine'
            if d>1.65:return 'forward','close_gap'
            return 'back','reposition'
        if d>2.98 and b.pink<95:return 'forward','close_gap'
        return 'attack','strike'
    if b.animal_kind=='bird' and abs(v)>7 and abs(u)<15 and -25<pitch<65:
        op='look_down' if v>0 else 'look_up'
        if not reverses(hist,op):return op,'bird_aim'
    if b.hit_run and s['ticks']-b.last_attack<64 and 2.96<d<8 and abs(u)<13 and abs(v)<19:
        if abs(pitch)>35:return 'look_level','face_path'
        return 'forward_jump' if b.day.still else 'forward','follow_hit'
    # Look back to the horizon after crafting, including when a distant pig
    # remains visible near the top of the downward-facing view.
    if not near and abs(pitch)>24 and (pitch*v<=0 or abs(v)<13):return 'look_level','face_path'
    # Correct large lateral errors in one macro. Predict the next heading
    # from angular speed in world space so our own yaw is not counted twice.
    err=math.degrees(math.atan2(u,31.))
    lead=float(np.clip(b.side_rate,-14.,14.)) if b.side_rate*u>0 else 0.
    # Keep a moving target vertically centered after knockback. Never chase a
    # high target with camera-down recovery just because the detector blinked.
    if b.hit_run and abs(lead)>5 and abs(err+lead)>16 and abs(u)>6 and b.aim_run<2:
        return turn15(err+lead),'lead_target'
    if b.cue in ('coat','bird') and abs(v)>13 and abs(u)<16 and -30<pitch<40:
        op='look_down' if v>0 else 'look_up'
        if not reverses(hist,op) and b.aim_run<2:return op,'aim'
    if abs(err)>42 or (b.cue=='pink' and (abs(err)>33 or (abs(err)>23 and abs(err+lead)>37))):
        if not hist or not hist[-1].endswith('_big'):
            return turn15(err)+'_big','intercept'
    if near and abs(u)<9 and abs(v)<9 and b.pink_center:return 'attack','strike'
    if not near and abs(u)<10 and abs(v)<17 and 2.98<d<3.85 and b.pink>28:
        return 'forward','close_gap'
    op=turn15(u) if abs(u)>=abs(v)*.88 else ('look_down' if v>0 else 'look_up')
    if op.startswith('look') and abs(pitch)>=62:op='look_level'
    bounce=reverses(hist,op)
    if near and not aligned:
        if bounce and b.aim_run>=2:return ('back' if d<2.05 else 'forward'),'reposition'
        return op,'aim'
    if abs(u)>7 and not bounce and b.aim_run<3:return turn15(u),'aim'
    if abs(u)>21 and b.aim_run>=3:return 'back','reposition'
    if d<1.7 and aligned:return 'back','reposition'
    if b.day.still>=1:return 'forward_jump','pursue'
    return 'forward','pursue'
