"""V7 student with auxiliary RGB perception and short lived world bearings."""
import math
import numpy as np
import trees
from hunt import scout_pig
from return_path import ReturnPath
from field import Field
from camp import Camp
from ore_track import OreTrack
from vein import Vein
from tracking import WoodTrack,reverses,turn15
from student import I,vectorize,TASK_INDEX
from joint import Skills as Base
from landmarks import Memory,tree_view,landscape,wrap

def turn(delta):
    return ('turn_right' if delta>0 else 'turn_left')+('_big' if abs(delta)>39 else '')

class Skills(Base):
    def __init__(self,*args):
        super().__init__(*args)
        self.trees=trees.load();self.wood=WoodTrack()
        self.mem=Memory()
        self.traceback=ReturnPath()
        self.field=Field()
        self.camp=Camp()
        self.mine.camp=self.camp
        self.mine_origin=None
        self.high_ground=[]
        self.climb_goal=None
        self.climb_until=0
        self.climb_retry=0
        self.return_until=0
        self.ore_track=OreTrack();self.vein=Vein()
        self.scout_due=0;self.scout_hits=0;self.hint=None;self.underground=False
        self.no_walk=0;self.last_position=None;self.no_walk_since=0
        self.cache=None
        self.tree=None;self.ore_target=None;self.ore_raw=None
        self.sectors=[];self.route=None;self.route_left=0;self.next_scan=0
        self.blocked=0;self.last_cut=-999
        self.no_progress=0;self.failures=0;self.last_log=-999
        self.pursuit={'animal':0,'coal':0};self.retry={'animal':0,'coal':0}
    def detect(self,img):
        if self.cache is None:self.cache=super().detect(img)
        return self.cache
    def observe(self,s,b,m):
        super().observe(s,b,m)
        self.camp.observe(s,b,m,self.reason)
        self.vein.observe(self,s,b,m)
        self.wood.observe(s,b,self.reason,self.tree)
        self.field.observe(self,s,b,m)
        if self.ore_track.observe(self,s,b,m):
            self.field.rescue.moves.clear()
            self.field.recent.clear()
            self.field.blocked=self.blocked=0
        self.traceback.observe(s,b,m,self.reason)
        if (b['sky'] and b['air']>=295 and not self.wet and abs(b['y']-round(b['y']))<.04
            and not self.trial and not self.climb_goal):
            point=(b['x'],b['z'],b['y'])
            if not self.high_ground or math.dist(point,self.high_ground[-1])>1.5:
                self.high_ground=(self.high_ground+[point])[-60:]
        if self.climb_goal:
            x,z,y=self.climb_goal
            if (b['sky'] and (b['y']>=y-.5 or math.hypot(b['x']-x,b['z']-z)<2)) or b['ticks']>=self.climb_until or b['coal']:
                self.climb_goal=None;self.climb_retry=b['ticks']+280
        if b['sky'] and not self.trial and not self.day.tunnel and not self.return_until:
            self.mine_origin=b['y']
        if self.return_until and (b['sky'] or b['ticks']>=self.return_until):
            self.return_until=0
        lost_pick=s['wooden_pickaxe'] and not b['wooden_pickaxe']
        too_deep=(self.mine_origin is not None and self.mine_origin-b['y']>1.6)
        worn=self.day.pick_cost>=46 and b['wooden_pickaxe']==1 and b['planks']+4*b['log']<9
        if (lost_pick or (s['hand']=='wooden_pickaxe' and self.phase=='torch' and
                (worn or too_deep) and self.probe is None and not b['coal'] and not b['torch'] and b['ticks']-self.day.last_ore>100)) and not b['sky']:
            if not self.return_until and not self.reason.startswith('exit_'):self.return_until=b['ticks']+420
            if not self.climb_goal and b['ticks']>=self.climb_retry and (worn or too_deep):
                # Seeing sky at the bottom of a ravine is not a successful exit.
                # Use a previously visited, elevated patch, never a map query.
                self.climb_goal=next((p for p in reversed(self.high_ground)
                    if p[2]>=b['y']+3 and 5<math.hypot(p[0]-b['x'],p[1]-b['z'])<=17),None)
                if self.climb_goal:
                    self.climb_until=b['ticks']+320;self.traceback.started=None
            self.probe_next=max(self.probe_next,b['ticks']+680)
            self.underground=True
            self.sectors=[];self.route=None;self.route_left=0
            self.day.tunnel=None;self.day.queue.clear();self.bail=[];self.probe=None
        if b['sky'] or b['coal'] or b['torch'] or (b['wooden_pickaxe'] and not self.return_until):self.underground=False
        if b['meat']>s['meat']:self.mem.forget('animal')
        if b['coal']>s['coal']:
            self.mem.forget('coal');self.mine.pickup_until=0
        elif (self.reason=='mine_drift' and self.probe and b['xp']>s['xp']
              and s['hand']=='wooden_pickaxe' and s['ticks']-self.last_attack>160):
            self.mine.remember_drop(b,'xp')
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
            return self.stock_up(s)
        return False

    def policy(self,obs,s):
        self.camp.cmd=None
        inp,bias,phase=self.plan_action(obs,s)
        # Apply after the neural and rule branches, including active tunnels.
        # Deliberate shaft construction, safety checks, tracking and recipe
        # actions are handled separately.
        if (phase in ('torch','tools','survive_day') and not self.chasing and not self.trial
                and self.reason in ('','rock','coal_aim') and not self.swimming and not self.avoid
                and s['ticks']<self.deadline and not self.danger):
            self.pitch_guard(inp['mask'],bias,s,phase)
        choice=self.field.step(self,s,obs['pov'],phase,None)
        action=None
        if phase=='shelter':
            if choice or self.swimming or s['air']<295 or self.danger:
                if self.camp.origin is not None:self.camp.reset()
                if not choice:choice=('forward_jump','camp_escape')
            else:
                if self.camp.stage in ('room','furnish') and self.intent!='workshop':
                    action=self.camp.wait('camp_hold')
                else:
                    action=self.camp.next(self,s,obs)
            self.roof_verified=self.camp.closed
            self.inspect=0
        if action:
            k,self.reason=action
            assert obs['mask'][I[k]],action
            self.trial=False
            self.mine.cut=None
            inp['mask'][:]=False
            inp['mask'][I[k]]=True
            bias[:]=-60.
            bias[I[k]]=60.
            self.scale=.1
            return inp,bias,phase
        if choice and obs['mask'][I[choice[0]]]:
            k,self.reason=choice
            inp['mask'][I[k]]=True
            bias[:]=np.minimum(bias,7.);bias[I[k]]=60.;self.scale=.1
        if self.reason in ('birch_left','birch_right'):
            self.camp.act('sneak',self.reason,[{'sneak':1,self.reason.split('_')[1]:1},{}])
            inp['mask'][:]=False
            inp['mask'][I['sneak']]=True
        if self.reason!='strike' or self.cue not in ('pink','coat','bird'):
            inp['mask'][I['attack']]=False
        if phase=='torch' and not self.trial and self.reason not in ('ore_break','ore_foot','vein_sample','clear_overhead','clear_bank','pit_cut'):
            inp['mask'][I['chop']]=False
        if self.trial and self.reason=='probe':self.reason=self.mine.label
        if self.reason not in ('mine_stairs','mine_drift'):self.mine.cut=None
        assert inp['mask'].any()
        return inp,bias,phase

    def pitch_guard(self,mask,bias,s,phase):
        hist=self.history
        if not hist or not hist[-1].startswith('look_'):return
        pitch=s['pitch']
        vertical=['look_down','look_up','look_level']
        note=self.day.scan_note
        rock=phase=='torch' and note and note[0]>.78 and s['hand']=='wooden_pickaxe'
        ore=phase=='torch' and self.ore_track.aim is not None
        streak=0
        for op in reversed(hist[-4:]):
            if not op.startswith('look_'):break
            streak+=1
        if hist[-1]=='look_down':disabled=['look_up','look_level']
        elif hist[-1]=='look_up':disabled=['look_down','look_level']
        else:disabled=vertical
        # No 30 -> 45 -> level -> 15 loop. At the bottom of the scan
        # clear the obstruction if supported, otherwise choose a new heading.
        if streak>=2 and not ore or streak>=3 or abs(pitch)>34:
            disabled=vertical
        if abs(pitch)>34 and streak<2 and not rock:
            disabled=['look_up','look_down']
        active=[k for k in disabled if mask[I[k]]]
        if not active:return
        forced=any(bias[I[k]]>=18 for k in active)
        for k in active:mask[I[k]]=False
        if (forced or streak>=2 or hist[-1]=='look_level') and not any(
                mask[j] and v>=18 for j,v in enumerate(bias)):
            if rock and -20<=pitch<=46 and hist[-6:].count('chop')<3 and not self.drop:
                action='chop'
            elif abs(pitch)<=20 and self.day.tunnel and not self.wet and not self.drop and self.day.still<2:
                action='forward'
            else:action='turn_right_big'
            if not mask[I[action]]:action='turn_right'
            if mask[I[action]]:
                self.reason='settle_view'
                bias[I[action]]=45.;self.scale=.15
        assert mask.any()

    def plan_action(self,obs,s):
        self.cache=None;self.tree=None;self.ore_target=None;self.ore_raw=None;self.hint=None
        t=s['ticks'];img=obs['pov'];pitch=s['pitch']
        self.mem.expire(s)
        inp,bias,phase=base=super().policy(obs,s)
        if phase=='shelter' or self.swimming or self.avoid or self.danger:
            if self.vein.active:self.vein.finish(self,'safety')
            return base
        need=self.short(s,phase)
        def steer(op,reason):
            if obs['mask'][I[op]]:
                inp['mask'][I[op]]=True;bias[:]=np.minimum(bias,7.)
                bias[I[op]]=58.;self.scale=.12;self.reason=reason
            return base
        if self.intent=='coal_torch' and phase=='torch' and s['coal'] and not s['torch'] and not self.chasing:
            op=self.vein.step(self,s,img)
            if op and obs['mask'][I[op[0]]]:
                inp['mask'][I['craft_torch']]=False
                return steer(*op)
            if self.vein.active:self.vein.finish(self,'mask')
            if not self.reason and s['stick'] and obs['mask'][I['craft_torch']]:
                return steer('craft_torch','make_light')
            return base
        if phase=='survive_day' and s['torch'] and not self.chasing and not self.reason:
            # The neural fallback can keep swinging even after crafting torches.
            # Stay interruptible for danger, eating, hunting and sunset.
            self.day.queue.clear();self.day.tunnel=None;self.bail=[];self.probe=None
            for name in ('chop','equip_pickaxe','attack','craft_stick','craft_table','place_table'):
                inp['mask'][I[name]]=False
            if (s['food']<16 and s['meat']) or self.took_hit:return base
            completed=(self.loot>=2 or s['meat']>=2) and s['dirt']+s['cobblestone']>=2
            if completed and not self.wet and not self.drop and s['air']>=295:
                if not s['sky'] and s['light']<9 and t<self.deadline-270:
                    escape=self.traceback.route(s,True)
                    if escape:return steer(*escape)
                if abs(pitch)>18:return steer('look_level','finish_level')
                return steer('sneak','wait_sunset')
        if t>=self.deadline-270:return base
        if (self.intent=='coal_torch' and phase=='torch' and t<self.deadline-480 and not self.chasing and not self.took_hit
            and not s['coal'] and not s['torch'] and s['hand']=='wooden_pickaxe'
            and self.reason in ('','rock','probe') and not (self.wet or self.drop or self.deep or self.cactus or self.falling)
            and s['air']>=295 and s['life']>=10):
            override=self.ore_track.step(self,s,img)
            if override and obs['mask'][I[override[0]]]:
                self.day.last_ore=t;self.day.queue.clear();self.day.tunnel=None
                self.bail=[];self.probe=None;self.trial=False
                self.mine.mode='';self.mine.steps=[];self.climb_goal=None;self.return_until=0
                self.probe_next=max(self.probe_next,t+240)
                return steer(*override)
        else:self.ore_track.clear()
        if not self.chasing and self.reason in ('','rock','probe') and not self.trial:
            returning=not s['sky'] and not s['coal'] and not s['torch'] and (
                (self.return_until>t and phase in ('torch','tools')) or
                (need and phase=='tools' and (self.underground or (
                self.mining_start is not None and t-self.traceback.last_sky>90))))
            uphill=(self.climb_goal if t<self.climb_until and phase in ('tools','torch')
                    and not s['coal'] and not s['torch'] else None)
            route=self.traceback.route(s,returning or bool(uphill),uphill)
            if route:
                self.sectors=[];self.route=None;self.route_left=0
                self.day.tunnel=None;self.day.queue.clear();self.probe=None;self.bail=[]
                self.probe_next=max(self.probe_next,t+240)
                if self.wet and route[0] in ('forward','forward_jump'):
                    self.traceback.bans.append((s['yaw'],t+96))
                    return steer('turn_right_big','exit_bank')
                return steer(*route)
            if (self.intent=='hunt' and not self.reason and self.cue!='blocked' and not self.wet and s['wooden_sword'] and self.loot<2 and s['meat']<2 and t>=max(self.scout_due,self.rearm,self.cliff_until)
                and t<self.deadline-550 and not self.probe and not self.day.tunnel and not s['coal']
                and (s['wooden_pickaxe'] or not s['table_near']) and s['life']>6 and not self.drop):
                score,u,v,d=self.sighting
                # Let a marginal non-pink signal earn a second observation.
                if self.sensed and self.cue in ('coat','bird') and score>=.84 and abs(pitch)<=28 and d<=10:
                    delta=4*u+2-63.5
                    if abs(delta)>12 or self.matches==1:
                        self.scout_due=t+64
                        self.hint=(4*u+2,4*v+2,0)
                        op=turn15(delta)+('_big' if abs(delta)>28 else '') if abs(delta)>12 else 'sneak'
                        return steer(op,'verify_animal')
                self.hint=scout_pig(img,pitch)
                if self.hint:
                    delta=self.hint[0]-63.5
                    self.sectors=[];self.route=None;self.route_left=0;self.sweep=0
                    self.next_sweep=t+100;self.scout_due=t+48
                    return steer(turn15(delta)+('_big' if abs(delta)>28 else ''),'verify_pig')

        sand,land=landscape(img)
        if abs(pitch)<55 and not self.trial:
            if self.loot<2:
                score,u,v,d=self.detect(img)
                if ((self.cue=='pink' and score>=.65) or (self.cue=='coat' and score>.935)) and d<12:
                    self.mem.store(s,'animal',(score,4*u+2,4*v+2,d))
        kind,hit=None,None
        fresh_stem=False
        if need and (abs(pitch)<=34 or t-self.last_cut<220 or (abs(pitch)<=76 and t-self.wood.last_stem<=32)):
            kind,hit=tree_view(self.trees,img,pitch,self.wood.expected(s),self.wood.exclusion(s))
            upgrade=self.wood.kind=='crown'
            if hit and not self.wood.accept(s,kind,hit):kind,hit=None,None
            self.tree=(kind,hit) if hit else None
            if hit:
                fresh_stem=kind=='trunk' and upgrade
                if fresh_stem:
                    self.mem.forget('tree')
                    self.no_progress=self.failures=0
                    self.blocked=0
                self.mem.store(s,'tree',hit)
                self.mem.data['tree'].update(x=round(self.wood.lock[0],2),z=round(self.wood.lock[1],2))
        if self.chasing or self.reason or self.trial or self.day.tunnel is not None or self.bail:return base
        if phase=='torch' and not s['coal'] and not self.trial and not self.day.tunnel:
            # Searching is level. Only explicit ore, tunnel and trench plans
            # may request steep angles. Do not leave this choice to the logits.
            note=self.day.scan_note
            if note and note[0]<.66 and self.ore_track.aim is None:
                for k in ('look_down','look_up','look_level'):
                    if bias[I[k]]<18:inp['mask'][I[k]]=False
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
            stalled=self.wood.kind=='crown' and self.wood.crown_steps>=12
            if not fresh_stem and (cycle or stalled or self.no_progress>48 or self.failures>=8):
                self.wood.abandon(t,64 if cycle else 152)
                self.mem.forget('tree');self.tree=None
                self.no_progress=self.failures=0
                self.next_scan=t;self.route=None;self.route_left=0;self.sectors=[]
                return choose('back','break_tilt' if cycle else 'abandon_target')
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
                if self.blocked>=2 and kind=='crown' and t-self.last_cut>50 and self.history[-6:].count('chop')<2:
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
            search=(self.intent=='hunt' and s['wooden_sword'] and self.loot<2 and s['meat']<2 and t<self.deadline-600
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
                if self.intent!=('hunt' if key=='animal' else 'coal_torch'):continue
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
                    if abs(pitch)>22:return choose('look_level','hunt_level')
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
                self.route=None;self.next_scan=t+104;self.blocked=0
                self.sectors=[]
                return choose('back','leave_wall')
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
