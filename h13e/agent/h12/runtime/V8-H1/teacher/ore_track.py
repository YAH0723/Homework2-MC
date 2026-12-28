"""Track student-visible ore independently of dropped items and experience."""
import math
from landmarks import coal_view,wrap

def direction(s,q):
    # Camera ray in world angles. A steep downward view amplifies yaw changes.
    _,x,y,_=q
    p=math.radians(s['pitch'])
    f=math.cos(p)-(y-63.5)/31*math.sin(p)
    side=(x-63.5)/31
    vert=math.sin(p)+(y-63.5)/31*math.cos(p)
    return (s['yaw']+math.degrees(math.atan2(side,f)),
            math.degrees(math.atan2(vert,math.hypot(f,side))))

def near(a,b,degrees):
    p,q=math.radians(a[1]),math.radians(b[1])
    cosine=math.sin(p)*math.sin(q)+math.cos(p)*math.cos(q)*math.cos(math.radians(a[0]-b[0]))
    return cosine>=math.cos(math.radians(degrees))

class Evidence:
    def __init__(self):
        self.prev=None
        self.status='idle'
    def push(self,s,raw,just_hit,lock=None):
        prev,self.prev=self.prev,None
        self.status='absent'
        if not raw:return
        t=s['ticks']
        pos=(s['x'],s['y'],s['z'])
        ray=direction(s,raw)
        # A pick swing can leave a very confident crack overlay. Even when
        # already tracking, never credit the frame from the end of a swing.
        if just_hit:
            self.status='release'
            return
        if lock is not None:
            if near(lock,ray,20):
                self.status='tracked'
                return raw
            self.status='other_direction'
            return
        self.prev=(t,pos,ray,raw[0])
        self.status='pending'
        if prev is None:return
        t0,origin,last,score=prev
        if (8<=t-t0<=16 and math.dist(origin,pos)<.4
                and max(raw[0],score)>=.953 and near(last,ray,12)):
            self.status='confirmed'
            return raw
        self.status='inconsistent'

class OreTrack:
    def __init__(self):
        self.clear()
        self.retry=0;self.collect=None
    def clear(self):
        self.until=-1;self.aim=None;self.tries=0;self.swings=0;self.lost=0
        self.gate=Evidence();self.collect=None
        self.drop_hint=False;self.hit_tick=-1000
    def observe(self,b,s,r,m):
        # XP may arrive one action after a swing. It can request a pickup
        # attempt, but only a real inventory increase counts as a success.
        if r['coal']>s['coal']:
            self.clear()
            return True
        if self.collect and m=='forward' and b.reason=='ore_collect':
            # Compare the movement vector against the attempted bearing.
            # Being pushed along a wall can yield a large but useless step.
            a=math.radians(s['yaw'])
            ux,uz=-math.sin(a),math.cos(a)
            dx,dz=r['x']-s['x'],r['z']-s['z']
            along=dx*ux+dz*uz
            across=abs(dx*uz-dz*ux)
            if across>.16 and across>along*.9:
                if abs(ux)>.52 and abs(dx)<.12:
                    self.collect['normal']=-math.copysign(90.,ux)
                elif abs(uz)>.52 and abs(dz)<.12:
                    self.collect['normal']=0. if uz>0 else 180.
            self.collect['blocked']=along<.20 or 'normal' in self.collect
        if m=='chop' and b.reason in ('ore_break','vein_sample','ore_foot'):
            self.hit_tick=r['ticks']
        if (b.reason.startswith(('ore_','vein_')) and 0<=r['ticks']-self.hit_tick<=24
                and r['xp']>s['xp'] and s['hand']=='wooden_pickaxe'):
            self.drop_hint=True
            return True
        return False
    def begin_pickup(self,s):
        self.clear()
        self.retry=s['ticks']+64
        self.collect=dict(origin=(s['x'],s['z']),y=s['y'],end=s['ticks']+256,
                          stage='go',clears=0,advances=0)
    def step(self,b,s,img):
        t=s['ticks']
        if self.drop_hint and not self.collect:
            self.begin_pickup(s)
            if b.history[-1:]==['chop']:return 'sneak','ore_release'
        if self.collect:
            c=self.collect
            moved=math.dist(c['origin'],(s['x'],s['z']))
            if (t>=c['end'] or moved>=3.1 or abs(s['y']-c['y'])>.45 or b.falling
                or t>=getattr(b,'deadline',11600)-480 or getattr(b,'took_hit',False)
                or any(getattr(b,k,False) for k in ('drop','deep','wet','danger','cactus','swimming'))):
                self.collect=None
                return
            if not b.stable:return 'sneak','ore_release'
            if c['stage']=='wait':
                c['stage']='go'
                return 'sneak','ore_release'
            if c['stage']=='go':
                if abs(s['pitch'])>15:return 'look_level','ore_level'
                if c.pop('blocked',False) or (c['advances'] and b.history[-1:]==['forward'] and getattr(b,'moved',1.)<.2):
                    if c['clears']>=2 or t+96>=c['end']:
                        self.collect=None;return
                    c['stage']='feet'
                else:
                    if c['advances']>=5:
                        self.collect=None;return
                    c['advances']+=1
                    return 'forward','ore_collect'
            if c['stage']=='feet':
                if 'normal' in c:
                    turn=wrap(c['normal']-s['yaw'])
                    if abs(turn)>7.6:
                        return ('turn_right' if turn>0 else 'turn_left'),'ore_foot_align'
                    del c['normal']
                # Aim for the next column, never dig straight down. The
                # crosshair intersects the ground beyond the player's cell.
                a=math.radians(s['yaw'])
                gap=min(((1-s[k]%1) if v>0 else s[k]%1)/abs(v)
                        for k,v in [('x',-math.sin(a)),('z',math.cos(a))] if abs(v)>1e-4)
                target=60 if gap<.5 else 45 if gap<.85 else 30
                if abs(s['pitch']-target)>7.6:
                    return ('look_down' if s['pitch']<target else 'look_up'),'ore_foot_aim'
                from excavate import material
                stone,dirt,wood,leaves=material(img)
                if (not stone and not dirt) or img[56:72,56:72].mean()<18:
                    self.collect=None;return
                c['stage']='wait';c['clears']+=1
                return 'chop','ore_foot'
        if t<self.retry:return
        if t>self.until and self.aim is not None:self.clear()
        b.ore_raw=coal_view(b.day.ore,img,self.aim is not None)
        just_hit=b.history[-1:] in (['chop'],['dig_down'],['attack'])
        b.ore_target=q=self.gate.push(s,b.ore_raw,just_hit,self.aim)
        if q:
            _,x,y,_=q
            self.aim=direction(s,q);self.until=t+88;self.lost=0
        # Allow a striking animation to clear before deciding to swing again.
        if just_hit and self.aim and self.swings:
            return 'sneak','ore_release'
        if self.aim is None:return
        if not q:self.lost+=1
        self.tries+=1
        if self.tries>10 or self.swings>=2 or (self.swings and self.lost):
            collect=self.swings and b.stable and not b.falling
            self.clear();self.retry=t+64
            if collect:
                self.begin_pickup(s)
                self.collect['advances']=1
                if abs(s['pitch'])>30:return 'look_level','ore_level'
                return 'forward','ore_collect'
            return
        if self.lost>3:
            self.clear();self.retry=t+32
            return
        dx=wrap(self.aim[0]-s['yaw']);dy=self.aim[1]-s['pitch']
        if q and abs(x-64)<=7 and abs(y-64)<=7:
            self.swings+=1
            return 'chop','ore_break'
        if abs(dy)>8 and (abs(dy)>=abs(dx) or abs(dx)<10) and -45<=s['pitch']+(15 if dy>0 else -15)<=75:
            return ('look_down' if dy>0 else 'look_up'),'ore_face'
        if abs(dx)>9:
            return ('turn_right' if dx>0 else 'turn_left'),'ore_face'
        if q and abs(x-64)<=11 and abs(y-64)<=11:
            self.swings+=1
            return 'chop','ore_break'
        return 'sneak','ore_verify'
