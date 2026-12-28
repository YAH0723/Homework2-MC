"""Explore beyond a visited patch, using only relative motion and the current view."""
from collections import Counter,deque
import math
import numpy as np
from tracking import turn15
from landmarks import landscape,wrap

def obstruction(img):
    patch=img[38:91,53:75].astype(np.int16)
    r,g,b=patch.transpose(2,0,1)
    bark=(r>g+4)&(g>b+4)&(r<160)&(b<75)
    darkleaf=(g>r+4)&(g>b+8)&(g<60)
    side=img[64:98].astype(np.int16)
    red,green,blue=side.transpose(2,0,1)
    turf=(green>red+4)&(green>blue+12)&(green>45)
    return bark.mean(),darkleaf.mean(),turf[:,12:43].mean(),turf[:,85:116].mean()

class Frontier:
    def __init__(self):
        self.visits=Counter()
        self.path=deque(maxlen=120)
        self.sectors=[]
        self.active=False
        self.goal=None
        self.next=0
        self.end=0
        self.legs=0
        self.bad=[]
        self.shade=deque(maxlen=64)
        self.trips=self.urgent=self.cool=self.until=self.clear_run=0
        self.exit_goal=None
        self.views=[]
        self.blocked_views=[]
        self.camera=deque(maxlen=8)
        self.reversals=0
        self.mouth=None
        self.reset_route()
    def remember_exit(self,s,p):
        # Use actual displacement: walking diagonally along a wall can produce
        # a much different direction from the one the camera was facing.
        yaw=math.degrees(math.atan2(p['x']-s['x'],s['z']-p['z']))
        self.mouth=(s['x'],s['z'],yaw,s['ticks'])
        self.exit_goal=self.goal=self.heading=None
        self.views=[];self.sectors=[];self.trail.clear()
        self.stuck=self.walk_steps=0
    def outward(self,s):
        if self.mouth is None:return None
        x,z,yaw,start=self.mouth
        if s['ticks']-start>=240 or math.hypot(s['x']-x,s['z']-z)>=6:
            self.mouth=None
            return None
        return yaw
    def unsafe(self,s):
        # Never steer straight back to a heading that the ledge guard rejected.
        if not (self.until or self.active):return
        t=s['ticks'];yaw=s['yaw']
        self.blocked_views=[(h,end) for h,end in self.blocked_views
                            if t<end and abs(wrap(h-yaw))>20]+[(yaw,t+160)]
        self.exit_goal=self.goal=None
        self.views=[v for v in self.views if abs(wrap(v[1]-yaw))>35]
        self.sectors=[v for v in self.sectors if abs(wrap(v[1]-yaw))>35]
    def choose_safe(self,views,t,s=None):
        self.blocked_views=[(h,end) for h,end in self.blocked_views if t<end]
        outward=self.outward(s) if s is not None else None
        if outward is not None and len(views)>=3:
            # Avoid pushing back down the corridor, including glancing angles.
            # Fall through to normal safety selection if the exit is unsafe.
            options=[(score,yaw) for score,yaw in views if
                     abs(wrap(yaw-outward))<=90 and
                     all(abs(wrap(yaw-h))>35 for h,_ in self.blocked_views)]
            if options:return max(options)[1]
        if not self.blocked_views:
            return max(views)[1] if len(views)>=6 else None
        # Prefer a safe heading already reached over reversing across an edge.
        safe=[(score,i,yaw) for i,(score,yaw) in enumerate(views)
              if all(abs(wrap(yaw-h))>35 for h,_ in self.blocked_views)]
        if not safe or len(views)<3:return None
        return max(safe)[2]
    def request(self,t):
        self.urgent=t+240
    def reset_route(self):
        self.heading=None
        self.exit_goal=None
        self.views=[]
        self.trail=deque(maxlen=100)
        self.fails=deque(maxlen=18)
        self.obstacles=deque(maxlen=10)
        self.bypass_after=0
        self.leg=None
        self.walked=self.peak=self.dist=0.
        self.stuck=self.turns=0
        self.elapsed=self.paused=0
        self.replans=0
        self.end_reason=''
        self.pause=''
        self.scan_from=None
        self.walk_steps=0
        self.clear_run=0
    def finish_route(self,t,reason):
        self.end_reason=reason;self.until=0;self.cool=t+440
        self.shade.clear();self.path.clear();self.reset(t+230)
        self.urgent=0
    def tick(self,b,s):
        if not self.until:return
        if s['ticks']>=b.deadline-650:self.finish_route(s['ticks'],'dusk')
        elif s['coal'] or s['torch'] or s['meat'] or b.first_meat is not None:
            self.finish_route(s['ticks'],'loot')
        elif self.elapsed>=2200:self.finish_route(s['ticks'],'timeout')
    def mark(self,s,why):
        pt=(s['x'],s['z'])
        if not any(math.dist(pt,q)<1.6 for q in self.fails):self.fails.append(pt)
        self.replans+=1;self.exit_goal=None;self.views=[];self.stuck=0
        self.trail.clear();self.walk_steps=0
        if why=='loop':self.heading=None
    def progress(self,b,s,r,m):
        if self.mouth is not None:self.outward(r)
        # A controller that yields must not immediately send us back to the
        # rejected view. Keep danger and recovery decisions outside navigation.
        if self.until or self.active:
            if b.reason in ('skip_birch','wall_obstructed','bank_release','bank_scan'):
                self.unsafe(s)
                self.camera.clear()
            elif (m.startswith('turn_') and not b.chasing and b.probe is None
                  and not b.field.rescue.pit and not b.reason.startswith(('ore_','vein_','exit_','pit_','escape_'))):
                self.camera.append((s['x'],s['z'],s['yaw'],m,b.reason))
                recent=list(self.camera)
                if (len(recent)==8 and any(x[-1] in ('forest_turn','explore_turn') for x in recent)
                    and max(math.hypot(x-s['x'],z-s['z']) for x,z,*_ in recent)<.45
                    and all(recent[i][3]==recent[i%2][3] for i in range(2,8))
                    and 'left' in recent[0][3]+recent[1][3] and 'right' in recent[0][3]+recent[1][3]):
                    for _,_,yaw,_,_ in recent[-2:]:
                        self.unsafe(dict(s,yaw=yaw))
                    self.reversals+=1;self.camera.clear()
            else:self.camera.clear()
        else:self.camera.clear()
        if not self.until:return
        dt=r['ticks']-s['ticks'];tag=b.reason
        pos=(r['x'],r['z']);prev=(s['x'],s['z'])
        moving=tag.startswith('forest_')
        assert not (moving and (b.field.rescue.pit or b.chasing or b.probe is not None))
        if not moving:
            self.paused+=dt
            if tag.startswith('pit_') and self.pause!='pit':self.mark(s,'pit')
            self.pause=tag.split('_')[0] or 'other'
            if self.pause in ('pit','exit','mine','ore','vein','dry') or b.chasing:
                self.exit_goal=None;self.views=[];self.clear_run=0
            return
        self.pause=''
        self.elapsed+=dt
        self.dist=math.dist(self.start,pos)
        self.peak=max(self.dist,self.peak)
        step=math.dist(prev,pos)
        self.walked+=step
        if tag=='forest_walk':
            self.walk_steps+=1
            self.stuck=self.stuck+1 if step<.28 else 0
            self.trail.append((prev,step))
            length=0
            for q,d in reversed(self.trail):
                length+=d
                if length>=30-1e-6:
                    if math.dist(q,pos)<6:self.mark(r,'loop')
                    break
    def score(self,s,sky,leaves,sand,land):
        x,z,yaw=s['x'],s['z'],s['yaw']
        rad=math.radians(yaw);dx,dz=-math.sin(rad),math.cos(rad)
        score=3*sky-1.8*leaves+2.5*land-.001*sand
        if self.heading is not None:score+=3.3*math.cos(math.radians(yaw-self.heading))
        gain=math.dist(self.start,(x+dx*10,z+dz*10))-math.dist(self.start,(x,z))
        score+=.42*gain
        if gain < -4 and self.peak>12:score-=5
        for length in (16,32,48):
            n=self.visits[math.floor((x+dx*length)/16),math.floor((z+dz*length)/16)]
            score+=.8 if not n else -.25*math.log1p(n)
        for u,v in self.fails:
            ahead=(u-x)*dx+(v-z)*dz
            side=abs((u-x)*dz-(v-z)*dx)
            if .25<ahead<13 and side<3.5:score-=7*(1-side/3.5)
        score-=5*sum(abs(wrap(yaw-h))<40 and math.dist((x,z),q)<7 for h,q in self.obstacles)
        return score
    def evacuate(self,b,s,img,phase):
        t=s['ticks']
        self.tick(b,s)
        if (phase!='torch' or not s['wooden_sword'] or not s['wooden_pickaxe'] or
            b.first_meat is not None or s['meat'] or s['coal'] or s['torch'] or
            t>=b.deadline-650 or b.mining_start is None):return
        r,g,blue=img[4:46,8:120].astype(np.int16).transpose(2,0,1)
        sky=((blue>r+22)&(blue>g+9)&(blue>151)).mean()
        leaves=((g>r+5)&(g>blue+9)&(g<157)).mean()
        if abs(s['pitch'])<=18:
            self.shade.append((t,leaves>.18 and (not s['sky'] or sky<.31)))
        if (b.chasing or b.pickup or b.probe is not None or b.day.tunnel is not None
            or b.ore_track.aim is not None or b.vein.active or b.day.scan_note and b.day.scan_note[0]>.74
            or b.return_until>t or b.climb_goal or b.field.rescue.pit or b.bail
            or b.took_hit or b.escape_until>t or b.detour or b.resume or b.mine.cut
            or s['life']<10 or s['air']<298 or b.trial and (b.reason!='probe' or b.mine.label!='hunt_and_wall')
            or b.reason.startswith(('exit_','clear_','escape_','dry_','pit_','bird_','collect_','spare_','rim_','ore_','vein_','make_','equip_','craft_','verify_','shore','edge_','recall_animal','remember_animal'))
            or b.cue in ('pink','bird','coat') and b.sighting[0]>.92 and b.sighting[3]<7):
            return
        x,z=s['x'],s['z']
        if not self.until:
            if t<self.cool:return
            if t>=self.urgent and (t-b.mining_start<720 or sum(flag for tick,flag in self.shade if t-tick<920)<30):return
            self.reset_route()
            self.trips+=1;self.start=(x,z);self.until=b.deadline-650;self.urgent=0
            self.reset(t+860)
            b.mem.forget('animal');b.route=None;b.sectors=[];b.sweep=0;b.recheck=None
        if abs(s['pitch'])>12:return 'look_level','forest_level'
        yaw=s['yaw'];sand,land=landscape(img)
        outward=self.outward(s)
        if (outward is not None and t-self.mouth[3]<48 and
                math.dist(self.mouth[:2],(x,z))<3 and abs(wrap(yaw-outward))<28 and
                not (self.stuck or b.field.blocked or b.blocked or b.drop or b.deep or
                     b.wet or b.swimming or b.falling or b.cactus or b.danger or b.avoid)
                and sand<1800 and land>0 and
                all(t>=end or abs(wrap(yaw-h))>35 for h,end in self.blocked_views)):
            return 'forward_jump','forest_exit'
        dist=math.dist(self.start,(x,z))
        self.clear_run=self.clear_run+1 if s['sky'] and sky>.42 and leaves<.16 and land>.10 and sand<1800 else 0
        if dist>=64 or (dist>=32 and self.clear_run>=3):
            self.finish_route(t,'range' if dist>=64 else 'clearing');return
        if self.exit_goal is None:
            if not self.views or math.dist(self.scan_from,(x,z))>2:
                self.views=[];self.scan_from=(x,z)
            bark,dark,_,_=obstruction(img)
            penalty=8*max(0,bark-.45)+4*max(0,dark-.55)
            self.views.append((self.score(s,sky,leaves,sand,land)-penalty,yaw))
            self.exit_goal=self.choose_safe(self.views,t,s)
            if self.exit_goal is None:
                self.views=self.views[-6:]
                return 'turn_right_big','forest_scan'
            self.views=[];self.walk_steps=0;self.leg=(x,z)
            if self.heading is None:self.heading=self.exit_goal
        delta=wrap(self.exit_goal-yaw)
        if abs(delta)>21:return turn15(delta)+('_big' if abs(delta)>44 else ''),'forest_turn'
        # Steer around a nearby trunk. Re-evaluate the new view before walking.
        if self.stuck>=1 and t>=self.bypass_after and sand<1800:
            bark,dark,left,right=obstruction(img)
            if bark>.65 and max(left,right)>.44 and abs(left-right)>.25:
                offset=60 if right>left else -60
                if not any(t<end and abs(wrap(yaw+offset-h))<36 for h,end in self.blocked_views):
                    self.obstacles.append((yaw,(x,z)));self.mark(s,'trunk')
                    self.exit_goal=yaw+offset;self.leg=(x,z);self.bypass_after=t+112
                    return turn15(offset)+'_big','forest_bypass'
        if self.stuck>=3 or sand>2650 or land<-.24:
            self.obstacles.append((yaw,(x,z)));self.mark(s,'blocked');b.field.blocked=0
            return 'turn_right_big','forest_detour'
        if self.walk_steps>=6 and math.dist(self.leg,(x,z))>5 and abs(wrap(self.heading-yaw))>25:
            self.exit_goal=None;self.views=[]
        return ('forward_jump' if self.stuck or b.field.blocked or b.blocked else 'forward'),'forest_walk'
    def observe(self,s,r):
        x,z=r['x'],r['z']
        self.visits[math.floor(x/16),math.floor(z/16)]+=1
        self.path.append((x,z))
        if any(r[k]>s[k] for k in ('log','meat','coal','cobblestone','wooden_sword')):
            self.reset(r['ticks']+320)
            self.path.clear()
    def reset(self,t):
        self.active=False;self.sectors=[];self.goal=None;self.next=t
    def step(self,b,s,img,phase):
        if self.until:return
        t=s['ticks']
        wood=phase=='hunt' and b.stock_up(s)
        hunt=phase=='torch' and s['wooden_sword'] and not s['coal'] and not s['torch']
        if (not (wood or hunt) or t>b.deadline-590 or b.probe or b.day.tunnel
            or b.return_until>t or b.climb_goal or b.field.rescue.pit or b.bail
            or b.ore_track.aim is not None or b.vein.active or b.took_hit or b.escape_until>t
            or b.reason.startswith(('exit_','clear_','escape_','dry_','pit_','bird_','collect_','spare_','rim_'))
            or s['life']<10 or s['air']<298 or b.chasing or b.trial):
            if self.active:self.reset(t+80)
            return
        if wood and (b.reason=='cut_tree' or
                     (b.tree and b.tree[0]=='trunk' and
                      (b.tree[1][3]<4.3 or (b.tree[1][0]>=.95 and b.tree[1][3]<=8)))):
            self.reset(t+112);return
        if hunt and (b.reason in ('verify_animal','verify_pig') or
                     (b.cue in ('coat','bird','pink') and b.sighting[0]>.92 and b.sighting[3]<5)):
            return
        x,z=s['x'],s['z']
        if not self.active:
            if t<self.next or len(self.path)<90:return
            hist=list(self.path)
            walked=sum(math.dist(a,c) for a,c in zip(hist,hist[1:]))
            distance=math.dist(hist[0],hist[-1])
            if distance>19 or (walked<24 and distance>6):return
            self.active=True;self.origin=(x,z);self.end=t+580
            self.legs+=1
            b.mem.forget('animal');b.mem.forget('tree');b.route=None;b.sectors=[];b.sweep=0
        if t>=self.end or math.dist(self.origin,(x,z))>=36:
            self.reset(t+230);self.path.clear();return
        if abs(s['pitch'])>12:return 'look_level','explore_level'
        yaw=s['yaw']
        sand,land=landscape(img)
        if self.goal is None:
            rad=math.radians(yaw)
            score=2*land-.00065*sand
            for dist in (12,24,36,48):
                n=self.visits[math.floor((x-dist*math.sin(rad))/16),math.floor((z+dist*math.cos(rad))/16)]
                score+=.8 if not n else -.26*math.log1p(n)
            score-=4*sum(abs(wrap(yaw-h))<40 for h in self.bad[-3:])
            self.sectors.append((score,yaw))
            self.goal=self.choose_safe(self.sectors,t,s)
            if self.goal is None:
                self.sectors=self.sectors[-6:]
                return 'turn_right_big','explore_scan'
            self.sectors=[]
        delta=wrap(self.goal-yaw)
        if abs(delta)>24:return turn15(delta)+('_big' if abs(delta)>44 else ''),'explore_turn'
        if b.field.blocked>=3 or sand>3100 or land<-.27:
            self.bad.append(yaw);self.goal=None;b.field.blocked=0
            return 'turn_right_big','explore_detour'
        return ('forward_jump' if b.field.blocked or b.blocked else 'forward'),'explore_walk'

