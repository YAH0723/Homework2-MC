"""V7 student with auxiliary RGB perception and short lived world bearings."""
import math
import numpy as np
import trees
from tracking import turn15
from tracking import WoodTrack,reverses,turn15
from student import I,vectorize,TASK_INDEX
from joint import Skills as Base
from landmarks import Memory,tree_view,coal_view,landscape,wrap

def turn(delta):
    return ('turn_right' if delta>0 else 'turn_left')+('_big' if abs(delta)>39 else '')

class Skills(Base):
    def __init__(self,*args):
        super().__init__(*args)
        self.trees=trees.load();self.wood=WoodTrack()
        self.mem=Memory()
        self.cache=None
        self.tree=None;self.ore_target=None
        self.sectors=[];self.route=None;self.route_left=0;self.next_scan=0
        self.blocked=0;self.skip_tree=0;self.last_cut=-999
        self.no_progress=0;self.failures=0;self.last_log=-999
        self.pursuit={'animal':0,'coal':0};self.retry={'animal':0,'coal':0}
    def detect(self,img):
        if self.cache is None:self.cache=super().detect(img)
        return self.cache
    def observe(self,s,b,m):
        super().observe(s,b,m)
        self.wood.observe(s,b,self.reason,self.tree)
        if b['meat']>s['meat']:self.mem.forget('animal')
        if b['coal']>s['coal']:self.mem.forget('coal')
        if m in ('forward','forward_jump'):
            self.blocked=self.blocked+1 if self.moved<.37 and b['y']<s['y']+.25 else 0
        if self.reason=='cut_tree':
            self.last_cut=b['ticks'];self.failures+=1
        if b['log']>s['log']:
            self.last_log=b['ticks'];self.no_progress=self.failures=0
        if self.reason.startswith(('tree_','cut_tree','remember_tree')):
            self.no_progress+=1

    def short(self,s,phase):
        value=s['log']*4+s['planks']
        table=s['crafting_table'] or s['table_near']
        if phase=='tools':
            return value<3+2*(s['stick']<3)+4*(not table)
        if phase=='hunt' and not s['wooden_sword']:
            if value<2+2*(not s['stick'])+4*(not table):return True
            return bool(not table and s['log']==2 and not s['planks'] and self.spare_until and s['ticks']<self.spare_until)
        return False

    def policy(self,obs,s):
        self.cache=None;self.tree=None;self.ore_target=None
        t=s['ticks'];img=obs['pov'];pitch=s['pitch']
        self.mem.expire(s)
        inp,bias,phase=base=super().policy(obs,s)
        if phase=='shelter' or t>=self.deadline-270 or self.swimming or self.avoid or self.danger:return base
        need=self.short(s,phase)
        sand,land=landscape(img)
        if abs(pitch)<55 and not self.trial:
            if not s['torch'] and not s['coal']:
                self.ore_target=coal_view(self.day.ore,img)
                self.mem.store(s,'coal',self.ore_target)
            if self.loot<2:
                score,u,v,d=self.detect(img)
                if ((self.cue=='pink' and score>=.65) or (self.cue=='coat' and score>.965)) and d<12:
                    self.mem.store(s,'animal',(score,4*u+2,4*v+2,d))
        kind,hit=None,None
        if need and t>=self.skip_tree and (abs(pitch)<=34 or t-self.last_cut<220 or (abs(pitch)<=76 and t-self.wood.last_stem<=32)):
            kind,hit=tree_view(self.trees,img,pitch,self.wood.expected(s))
            if hit and not self.wood.accept(s,kind,hit):kind,hit=None,None
            self.tree=(kind,hit) if hit else None
            if hit:
                self.mem.store(s,'tree',hit)
                self.mem.data['tree'].update(x=round(self.wood.lock[0],2),z=round(self.wood.lock[1],2))
        if self.chasing or self.reason or self.trial or self.day.tunnel is not None or self.bail:return base
        if not need and (phase in ('hunt','tools') or s['coal'] or
                         (phase=='torch' and s['hand']!='wooden_pickaxe')):return base
        def choose(op,why):
            if obs['mask'][I[op]]:
                inp['mask'][I[op]]=True;bias[:]=np.minimum(bias,7.)
                bias[I[op]]=58.;self.scale=.12;self.reason=why
            return base
        def walk(reason):
            if self.wet:return choose('turn_right_big','bank_detour')
            if self.blocked>=4:
                self.blocked=0
                return choose('turn_right_big','detour')
            return choose('forward_jump' if self.blocked or (need and land>.18 and not sand>3400) else 'forward',reason)
        if need:
            inp['vec']=vectorize(s,TASK_INDEX['wood'])
            collecting=self.wood.collect(s,kind,hit,self.blocked,self.wet)
            if collecting:return choose(*collecting)
            # A periodic tilt/reset sequence indicates an unreliable sighting.
            hist=self.history
            cycle=any(len(hist)>=n*2 and hist[-n:]==hist[-2*n:-n] and 'look_level' in hist[-n:] and
                      all(a.startswith('look') for a in hist[-n:]) for n in (2,3,4,5))
            if cycle:
                self.mem.forget('tree');self.wood.reset();self.skip_tree=t+64
                self.sectors=[];self.route=None;self.next_scan=t
                return choose('back','break_tilt')
            if self.no_progress>48 or self.failures>=8:
                self.wood.reset()
                self.skip_tree=t+152;self.mem.forget('tree')
                self.no_progress=self.failures=0
                self.next_scan=t;self.route=None;self.sectors=[]
                return choose('back','abandon_target')
            def adjust(op,why):
                if self.wood.align>=5 or reverses(self.history,op):
                    if abs(pitch)>20:return choose('look_level','tree_reset')
                    if self.wet or self.blocked>=2:return choose('back','tree_reposition')
                    return choose('forward_jump' if self.blocked else 'forward','tree_reposition')
                return choose(op,why)
            if hit:
                self.route=None;self.sectors=[]
                score,u,v,d=hit
                du=u-63.5;dv=v-63.5
                delta=math.degrees(math.atan2(du,31.))
                if kind=='trunk' and d<3.65:
                    tol=6.5 if d<2.25 else 4.75
                    if abs(du)>tol:return adjust(turn15(du),'tree_align')
                    if abs(dv)>tol and -74<pitch<60:
                        op='look_down' if dv>0 else 'look_up'
                        if not (reverses(self.history,op) and abs(dv)<8):return adjust(op,'tree_aim')
                    return choose('chop','cut_tree')
                if abs(pitch)>16:return choose('look_level','tree_level')
                if abs(delta)>13:return adjust(turn15(delta),'tree_face')
                if self.blocked>=2 and kind=='crown' and t-self.last_cut>50:
                    return choose('chop','tree_clear')
                if kind=='trunk' and not self.wet and not self.blocked:return choose('forward','tree_approach')
                return walk('tree_approach')
            if abs(pitch)>=14 and self.history[-1:] in (['look_up'],['look_down']) and t-self.wood.last_stem<=16 and not self.wet:
                if abs(pitch)<=30:return choose('forward' if not self.blocked else 'back','tree_reposition')
                return choose('look_level','tree_level')
            if abs(pitch)>14:return choose('look_level','tree_level')
            if 'tree' in self.mem.data:
                delta,d=self.mem.bearing(s,'tree')
                age=t-self.mem.data['tree']['t']
                if t-self.last_log<=16 and self.history[-1:]==['chop']:
                    return choose('look_up','tree_recheck')
                if d>1.25 and age<380 and not (sand>3800 and land<-.35 and age>64):
                    if abs(delta)>13:return adjust(turn15(delta),'remember_turn')
                    return walk('remember_tree')
                self.mem.forget('tree');self.next_scan=t
        elif not self.wet and s['life']>6 and s['air']>=295:
            search=(s['wooden_sword'] and self.loot<2 and s['meat']<2 and t<self.deadline-600
                    and not self.day.queue and not self.day.tunnel and not self.probe and not self.resume
                    and abs(s['y']-round(s['y']))<.05 and s['sky'] and not self.drop)
            if search and (self.sweep or t>=self.next_sweep) and t>=self.rearm:
                if abs(pitch)>14:return choose('look_level','hunt_level')
                # Scan the recalled sector first. A sweep is bounded and can be
                # interrupted by a confirmed sighting on the next observation.
                if not self.sweep:
                    self.sweep=6;self.next_sweep=t+900
                    if 'animal' in self.mem.data:
                        delta,_=self.mem.bearing(s,'animal')
                        if abs(delta)>20:return choose(turn(delta),'remember_animal')
                self.sweep-=1
                if not self.sweep:self.next_sweep=t+900
                return choose('turn_right_big','hunt_scan')
            for key in ('animal','coal'):
                if key not in self.mem.data or t<self.retry[key]:continue
                if key=='animal' and (not s['wooden_sword'] or self.loot>=2 or s['meat']>=2 or t<self.rearm):continue
                if key=='coal' and (s['torch'] or s['coal'] or s['hand']!='wooden_pickaxe'):continue
                r=self.mem.data[key]
                if key=='coal' and r['n']<2 and r['score']<.95:continue
                delta,d=self.mem.bearing(s,key)
                if d>24:continue
                if self.pursuit[key]>=min(24,12+int(d*2)):
                    self.mem.forget(key);self.pursuit[key]=0;self.retry[key]=t+240;continue
                self.pursuit[key]+=1
                if key=='animal':
                    if abs(pitch)>18:return choose('look_level','hunt_level')
                    if abs(delta)>14:return choose(turn15(delta) if abs(delta)<45 else turn(delta),'remember_animal')
                    if d<1.8:
                        self.mem.forget(key);self.pursuit[key]=0;continue
                if abs(delta)>13:return choose(turn(delta),'remember_'+key)
                if key=='coal' and self.ore_target:
                    _,u,v,_=self.ore_target
                    if abs(u-64)>7:return choose(turn(u-64),'coal_aim')
                    if abs(v-64)>8 and -32<pitch<40:return choose('look_down' if v>64 else 'look_up','coal_aim')
                    return base
                if d>1.6:return walk('remember_'+key)
                self.mem.forget(key);self.pursuit[key]=0
        # Compare headings once, then walk a bounded segment instead of spinning on sand.
        if self.route_left and self.route is not None:
            self.route_left-=1
            delta=wrap(self.route-s['yaw'])
            if abs(delta)>26:return choose(turn(delta),'land_align')
            if self.wet or self.blocked>=3 or (sand>4000 and land<-.5 and self.route_left<6):
                self.route=None;self.next_scan=t;self.blocked=0
            else:return walk('land_walk')
        if self.sectors or (t>=self.next_scan and (need or (sand>2300 and land<.05 and not s['table_near']))):
            if abs(pitch)>14:return choose('look_level','scan_level')
            self.sectors.append((land-.9*self.wet-.000035*sand,s['yaw']))
            if len(self.sectors)<6:return choose('turn_right_big','land_scan')
            _,self.route=max(self.sectors,key=lambda a:a[0])
            self.sectors=[];self.route_left=9;self.next_scan=t+150
            delta=wrap(self.route-s['yaw'])
            if abs(delta)>26:return choose(turn(delta),'land_align')
            return walk('land_walk')
        return base
