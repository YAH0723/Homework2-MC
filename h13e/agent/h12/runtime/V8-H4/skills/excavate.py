"""Excavate a stair to stone, then a short two-block-high drift."""
import math
from wall import Walls,birch_face,isolated_gray
from landmarks import wrap
from tracking import turn15
import numpy as np

def material(img):
    p=img[56:72,56:72].astype(np.int16)
    r,g,b=p.transpose(2,0,1)
    neutral=np.ptp(p,axis=2)<17
    stone=(neutral&(g>22)&(g<174)).mean()>.55
    dirt=((r>g+8)&(g>b+3)&(r<174)).mean()>.36
    wood=((r>g+5)&(g>b+7)&(r<154)&(b<66)).mean()>.54
    leaves=((g>r+6)&(g>b+10)).mean()>.33
    return stone,dirt,wood,leaves

def centered(s,heading):
    # The 0.6-wide avatar must fit in one column transverse to the cut.
    side='z' if round(heading/90)%2 else 'x'
    return .301<=s[side]%1<=.699

class Excavation:
    def __init__(self):
        self.mode='';self.steps=[];self.attempt=0;self.stone_start=None
        self.xy=None;self.no_gain=0;self.blocks=0;self.last=0
        self.paused_until=0;self.adjust=0
        self.walls=Walls();self.label='';self.source=''
        self.depth=0.;self.stop_reason='';self.plan_yaw=0
        self.cut=None;self.step_y=None;self.last_layer=None
        self.pickup_until=0;self.pickup_origin=None;self.pickup_kind=''
        self.dim_used=False;self.foot_attempt=None;self.recut=False
        self.face_until=-1;self.face_again=-1;self.face_yaw=0
        self.soil_state='';self.before=None;self.retried=False
        self.flat_passes=0;self.step_stone=False;self.layer_y=None
        self.last_face=-999;self.drop_size=0.;self.landing=0
        self.soil_run=0;self.prev_stone=0;self.prev_dirt=0
    def wall_distance(self,s,initial_stone):
        # Inventory gain is the first reliable contact signal. Outside the
        # rock face, movement towards the wall consumes no tunnelling range.
        if self.source=='wall' and self.stone_start is None and s['cobblestone']>initial_stone:
            self.stone_start=(s['x'],s['z'])
        if self.stone_start is None:return 0.
        return math.dist(self.stone_start,(s['x'],s['z']))
    def remember_drop(self,s,why):
        if self.pickup_origin is None:
            self.pickup_origin=(s['x'],s['z'])
            self.pickup_until=s['ticks']+320
            self.pickup_kind=why
    def expand(self,name,s,repeat):
        if getattr(self,'camp',None) and self.camp.cmd is not None:
            assert name==self.camp.op and repeat==8
            return self.camp.cmd
        from mc_rl.macros import expand
        if name=='chop' and self.cut and s['hand']=='wooden_pickaxe':
            # Break one soil block or one wooden-pick stone block. Explicit
            # release prevents attack progress leaking into the next action.
            ticks=32 if self.cut=='retry' else 24
            return [{'attack':1}]*math.ceil(ticks/repeat)+[{}]
        return expand(name,s,repeat)
    def ground_allowed(self,b,s):
        return self.goal=='trench' and s['ticks']>=b.probe_next
    def stop(self,b,s,reason):
        self.stop_reason=reason
        self.mode='';self.steps=[];b.probe=None;b.trial=False
        self.paused_until=s['ticks']+190
        self.walls.next_scan=self.paused_until;self.walls.scanned=False;self.walls.left=0
        b.probe_next=max(b.probe_next,s['ticks']+470)
        b.day.queue.clear()
        if not s['sky']:
            b.return_until=s['ticks']+340
        elif not b.wet and not b.drop:
            b.bail=['turn_right_big','turn_right_big','forward_jump','forward']
    def action(self,b,s,img):
        t=s['ticks'];pitch=s['pitch']
        rock,coal,j,peak=b.day.scan_note
        stone,dirt,wood,leaves=material(img)
        dim=s['light']<3 and (img[40:92,36:92].mean()<28 or img[56:72,56:72].mean()<21)
        self.label='wall_search' if b.first_meat is not None else 'hunt_and_wall'
        if b.probe is None:
            self.mode=''
            if b.wet or b.deep or b.drop or b.cactus or b.falling or b.mining_start is None:return
            if t>=b.deadline-480 or s['life']<10 or dim:return
            if rock>.72 and abs(pitch)<=18 and isolated_gray(img):
                self.face_until=-1
                if b.ore_track.aim is None and not b.return_until and not b.climb_goal:
                    self.label='wall_obstructed'
                    return 'turn_right_big'
                return
            if rock>.72 and abs(pitch)<=18 and birch_face(img):
                self.face_until=-1
                if b.ore_track.aim is None and not b.return_until and not b.climb_goal:
                    self.label='skip_birch'
                    return 'turn_right_big'
                return
            # Stop on a plausible stone face during a jump. Recheck at rest
            # before starting a drift, even beneath a canopy.
            patch=img[56:72,56:72]
            gray=(np.ptp(patch,axis=2)<17).mean()
            if (rock>.78 and gray>.40 and abs(pitch)<=18 and t>=max(self.face_again,self.paused_until)
                and not b.return_until and not b.climb_goal and not b.stable):
                self.face_yaw=s['yaw'];self.face_until=t+40;self.face_again=t+160
            if t<self.face_until:
                self.label='wall_confirm'
                if not b.stable or abs(s['y']-round(s['y']))>.05:return 'sneak'
                delta=wrap(self.face_yaw-s['yaw'])
                if abs(delta)>8:return turn15(delta)
                self.face_until=-1
                if not stone and rock>.72 and gray>.35 and abs(pitch)<=15:
                    return 'forward'
            if not b.stable or abs(s['y']-round(s['y']))>.05:return
            reserve=(s['wooden_pickaxe']>=2 or s['planks']+4*s['log']>=3+2*(s['stick']<3)+4*int(not (s['table_near'] or s['crafting_table'])))
            if not reserve and b.day.pick_cost>=46:return
            if abs(pitch)>22:return 'look_level'
            face=rock>.76 and stone and abs(pitch)<=18
            if face and self.goal=='trench':
                if b.mining.route!='trial':return self.walls.seek(b,s,img)
                self.goal='mine'
            if face:self.last_face=t
            if b.intent=='find_wall':
                if face:
                    self.label='wall_confirm'
                    return 'sneak'
                return self.walls.seek(b,s,img)
            if not face:
                if b.sensed and b.cue in ('coat','bird') and b.sighting[0]>=.84 and t>=b.scout_due and t>=b.rearm:return
                if t<max(self.paused_until,b.return_until) or b.climb_goal or b.ore_track.aim is not None:return
                if (not self.ground_allowed(b,s)
                    or not s['sky'] or s['food']<10 or wood or b.sweep or b.resume or t>=b.deadline-1100):
                    return self.walls.seek(b,s,img)
                down=img[75:115,36:92].astype(np.int16)
                r,g,bl=down.transpose(2,0,1)
                if ((g>bl+13)&(g>=.78*r)&(g>45)|(r>g+10)&(g>bl+5)&(r<160)).mean()<.33:
                    return self.walls.seek(b,s,img)
                if s['y']<66 and t-b.field.rescue.last_wet<400:return
                if b.field.rescue.pit:return
                if not centered(s,s['yaw']):
                    self.label='center_stair'
                    self.adjust+=1
                    if self.adjust>=6:
                        self.adjust=0;b.probe_next=t+140
                        return 'turn_right_big'
                    # Move a little across the prospective trench, then re-evaluate
                    # the direction and the ground instead of starting off-centre.
                    return 'turn_right' if self.adjust%2 else 'forward'
                self.adjust=0
            elif t<self.paused_until and self.stop_reason in ('stalled','safety','limit'):return
            assert self.goal==('mine' if face else 'trench')
            self.step_y=None;self.last_layer=None;self.drop_size=0.;self.landing=0
            self.before=None;self.soil_state=''
            self.flat_passes=0;self.step_stone=False;self.layer_y=None
            self.dim_used=False;self.pickup_origin=None;self.pickup_until=0;self.pickup_kind=''
            self.foot_attempt=None;self.recut=False
            self.mode='drift' if face else 'stairs'
            self.source='wall' if face else 'ground'
            self.prev_stone=s['cobblestone'];self.prev_dirt=s['dirt'];self.soil_run=0
            self.depth=0.;self.stop_reason=''
            b.mining.started()
            self.steps=[];self.attempt+=1
            self.plan_yaw=s['yaw'] if face else 90*round(s['yaw']/90)
            self.xy=(s['x'],s['z']);self.no_gain=0;self.blocks=0
            self.last=s['cobblestone']+s['dirt']
            self.stone_start=None
            b.probe=(t,s['x'],s['y'],s['z'],s['cobblestone'])
            b.day.queue.clear();b.sectors=[];b.route=None;b.sweep=0
            b.return_until=0;b.climb_goal=None
        start,x,y,z,c=b.probe
        self.label='mine_'+self.mode
        self.depth=max(self.depth,y-s['y'])
        if self.step_y is not None:
            if abs(s['y']-round(s['y']))>.04 or not b.stable:
                if b.wet or b.drop or b.deep or t>=b.deadline-480:
                    self.stop(b,s,'unsafe_landing');return
                return 'sneak'
            self.drop_size=self.step_y-s['y'];self.step_y=None;self.landing+=1
            if self.mode=='stairs':
                # A pickup can be from a wall. Only a measured descent counts.
                self.flat_passes=self.flat_passes+1 if self.drop_size<.8 else 0
                if self.flat_passes>=2:
                    self.stop(b,s,'no_descent');return
            if self.drop_size>1.05:
                self.stop(b,s,'double_drop');return
        distance=self.wall_distance(s,c)
        # Follow an established tunnel beyond the usual darkness threshold.
        # A gain in XP is a hint to check for drops, never proof of coal.
        if (dim and self.mode=='drift' and not self.dim_used and self.landing and
            self.stone_start and math.dist(self.stone_start,(s['x'],s['z']))>=1):
            self.dim_used=True
            self.remember_drop(s,'drift')
        follow=(self.pickup_origin and self.mode=='drift' and t<self.pickup_until and
                math.dist(self.pickup_origin,(s['x'],s['z']))<2.9 and
                img[40:92,36:92].mean()>=16 and img[56:72,56:72].mean()>=10
                and not b.took_hit and s['air']>=298 and not b.falling)
        if (b.deep or b.wet or b.cactus or y-s['y']>7.2 or (dim and not follow) or s['life']<10
            or b.drop or (b.falling and y-s['y']>2.6)):
            self.stop(b,s,'safety');return
        span=12 if s['cobblestone']<8 and not dim else 9
        if t-start>2700 or t>=b.deadline-480 or (not follow and distance>=span):
            self.stop(b,s,'limit');return
        if b.falling or abs(s['y']-round(s['y']))>.06:return 'sneak'
        if b.mining.stalled(s):
            self.stop(b,s,'stalled');return
        # The stair must enter the rock layer, not just expose stone underfoot.
        # An extra step past the first stone floor puts rock beside the player.
        if not self.steps:
            if s['cobblestone']>self.prev_stone:self.soil_run=0
            else:self.soil_run+=max(0,s['dirt']-self.prev_dirt)
            self.prev_stone=s['cobblestone'];self.prev_dirt=s['dirt']
            if (self.source=='ground' and self.mode=='drift' and self.soil_run>=3
                    and dirt and not stone and not follow and not dim and y-s['y']<6.95):
                self.mode='stairs';self.label='mine_stairs';self.layer_y=None
                self.stone_start=None;self.no_gain=self.blocks=self.flat_passes=0
        if self.mode=='stairs' and y-s['y']>=2.95 and not self.steps and (
                (stone and rock>.72 and -15<=pitch<=33) or
                (stone and s['cobblestone']>=c+2 and self.soil_run==0)):
            self.last_layer=s['y']
            self.mode='drift';self.label='mine_drift';self.stone_start=(s['x'],s['z']);self.steps=[];self.no_gain=0;self.blocks=0
        if not self.steps:
            gain=s['dirt']+s['cobblestone']
            moved=math.hypot(s['x']-self.xy[0],s['z']-self.xy[1])
            if self.blocks:
                self.no_gain=self.no_gain+1 if moved<.36 and gain==self.last else 0
            if self.no_gain>=3 or (self.mode=='stairs' and y-s['y']>=6.95):
                self.stop(b,s,'stalled');return
            self.xy=(s['x'],s['z']);self.last=gain;self.blocks+=1
            if self.mode=='stairs':
                # First clear the next cell, then cut only its supporting block.
                # On an open level surface there's no face at head or foot level.
                self.steps=['align',0,'upper']
                self.step_stone=False
                if y-s['y']>.5 or self.no_gain or self.flat_passes:self.steps += [45,'lower']
                self.steps += [60,'step',0,'advance','brake']
            else:
                # A shallow angle hits the head block again when flush against
                # a rock face. Aim at the adjacent lower block, not underfoot.
                a=math.radians(s['yaw'])
                gap=min(((1-s[k]%1) if v>0 else s[k]%1)/abs(v)
                        for k,v in [('x',-math.sin(a)),('z',math.cos(a))] if abs(v)>1e-4)
                foot=60 if gap<.48 else 45 if gap<.85 else 30
                self.foot_attempt=None;self.recut=False
                self.steps=[0,'upper',foot,'lower','check_foot',0,'advance','brake']
        if self.steps and hasattr(b,'mining13'):
            action=b.mining13(s,img)
            if action:return action
        while self.steps:
            part=self.steps[0]
            if part=='align':
                a=wrap(self.plan_yaw-s['yaw'])
                if abs(a)>7.6:return turn15(a)
                self.steps.pop(0);continue
            if isinstance(part,int):
                if abs(pitch-part)<=7.6:self.steps.pop(0);continue
                if not part and abs(pitch)>16:return 'look_level'
                return 'look_down' if pitch<part else 'look_up'
            self.steps.pop(0)
            if part=='brake':return 'sneak'
            if part=='check_foot':
                if self.foot_attempt is not None and not self.recut:
                    before,loc=self.foot_attempt
                    after=img[56:72,56:72].astype(np.int16)
                    if (math.dist(loc,(s['x'],s['y'],s['z']))<.12 and
                        (np.abs(before-after).mean(2)<6).mean()>.84 and
                        (stone or dirt) and t<b.deadline-540):
                        self.recut=True;self.cut='retry'
                        return 'chop'
                continue
            if part=='advance':
                self.step_y=s['y']
                return 'forward'
            if part=='upper':
                if self.mode=='stairs':
                    # Dirt frequently satisfies both the wood and dirt colour tests.
                    # Clear the head first, or the two lower rays merely dig level.
                    if not (stone or dirt or self.flat_passes or self.no_gain):continue
                    self.cut='rock' if stone else 'soil'
                    return 'chop'
                if not (stone or dirt and not wood or self.no_gain):continue
            if part=='lower' and not (stone or dirt or self.no_gain or self.mode=='stairs' and leaves):continue
            if part=='verify':
                old,gain,pose=self.before
                current=img[55:73,55:73].astype(np.int16)
                changed=(np.abs(old-current).mean(2)>12).mean()
                if math.dist(pose,(s['x'],s['z'],s['y']))>.22 or abs(pitch-60)>7.6:
                    self.stop(b,s,'moved_during_cut');return
                if stone and rock>.8 and self.layer_y is None:
                    self.layer_y=s['y']-1.
                if s['dirt']+s['cobblestone']>gain:
                    self.soil_state='pickup';continue
                if changed>.36:
                    if self.soil_state!='settle':
                        self.soil_state='settle';self.steps.insert(0,'verify')
                        return 'sneak'
                    self.soil_state='changed';continue
                if self.retried:
                    self.soil_state='failed'
                    self.stop(b,s,'unverified');return
                self.retried=True;self.soil_state='retry';self.cut='retry'
                self.steps.insert(0,'verify')
                return 'chop'
            if part=='step':
                self.step_stone=bool(stone and rock>.72)
                if self.step_stone and self.layer_y is None:self.layer_y=s['y']
                if wood and not dirt or img[54:74,54:74].mean()<19:
                    self.stop(b,s,'unclear');return
                self.before=(img[55:73,55:73].astype(np.int16),s['dirt']+s['cobblestone'],(s['x'],s['z'],s['y']))
                self.retried=False;self.soil_state='check';self.steps.insert(0,'verify')
            if wood and not stone and not dirt and not self.no_gain:continue
            if part=='step' or part=='lower':
                self.cut='rock' if stone or rock>.8 else 'soil'
                if self.mode=='drift':
                    self.foot_attempt=(img[56:72,56:72].astype(np.int16),(s['x'],s['y'],s['z']))
                    if self.no_gain or follow:self.cut='retry'
            return 'chop'
