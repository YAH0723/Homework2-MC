"""Interruptible search, hunt, loot, and mining with a non-negotiable sunset cutoff."""
import numpy as np,torch,math
from probe import Skills as Base
from student import I
from hunt import find_target,chase,update,bird,gray_risk,small_bird
from landmarks import project
from rim import rim,walkable_center
from prey import Track,Forage
from canopy import Review
from terrain_guard import surfaces,shore_score

class Skills(Base):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.far_bird=None;self.edge_steps=0;self.bird_review=-1
        self.chasing=False;self.chase_start=0;self.misses=0;self.rearm=0;self.matches=0
        self.sighting=(0.,15,15,0.);self.sensed=False;self.pickup=0
        self.failed_swords=0;self.sword_moves=[]
        self.swimming=False;self.wet=False;self.swim_stuck=0;self.last_air=-1000
        self.reason='';self.swim_turn=0;self.bypass=0;self.dry_until=0
        self.jump_block=0;self.took_hit=False;self.heading=None;self.resume=0
        self.rim_blocks=[]
        self.mining_start=None;self.last_chase='';self.recent_swim=0;self.dune_turn=-1000
        self.hit_run=0;self.moved=0.;self.loot=0;self.first_meat=None
        self.recheck=None;self.review_after=0
        self.views=[];self.crossing=0;self.bearing=None;self.edgerun=0;self.waterline=0
        self.falling=False
        self.animal_fix=None;self.pink=0;self.pink_center=False
        self.last_side=1;self.aim_run=0;self.last_attack=-10000;self.last_exit=''
        self.pose=None;self.prey=Track();self.forage=Forage()
        self.review=Review()
        self.detour=[];self.pursuit_until=-1;self.last_bearing=None;self.side_rate=0.
        self.rim_side=0;self.cliff_until=0;self.escape_until=0
        self.cue=self.animal_kind='none';self.candidate=None
        self.sweep=0;self.next_sweep=0;self.last_seen=-999;self.last_view=(0.,0.,4.)
    def observe(self,s,b,m):
        super().observe(s,b,m)
        if m=='place_table' or b['wooden_sword']:
            self.failed_swords=0;self.sword_moves=[]
        if m=='craft_sword' and not b['wooden_sword'] and s['planks']>=2 and s['stick']>=1:
            self.failed_swords+=1
            if self.failed_swords%2==0:
                moves=[['back'],['turn_left_big','forward'],['turn_right_big','forward_jump'],
                       ['look_level','forward_jump','forward_jump'],
                       ['turn_left_big','turn_left_big','forward_jump','forward_jump','forward']]
                self.sword_moves=list(moves[min(len(moves)-1,self.failed_swords//2-1)])
        self.took_hit=b['life']<s['life']-.2
        self.falling=s['y']-b['y']>1.45
        self.moved=math.hypot(s['x']-b['x'],s['z']-b['z'])
        if self.swimming and m in ('forward_jump','forward'):
            self.swim_stuck=self.swim_stuck+1 if self.moved<.32 and b['y']<=s['y']+.10 else 0
        else:self.swim_stuck=0
        if b['air']<299:self.last_air=b['ticks']
        self.aim_run=self.aim_run+1 if self.reason=='aim' else 0
        if self.chasing:self.pursuit_until=b['ticks']+80
        if (self.falling or self.took_hit) and b['ticks']<=self.pursuit_until and not self.swimming:
            if self.escape_until<=b['ticks']:self.escape_until=b['ticks']+96
            self.cliff_until=b['ticks']+240
            self.detour=[];self.day.queue.clear();self.day.tunnel=None;self.probe=None
            if self.chasing:self.finish(b['ticks'],'danger',240)
            self.resume=0;self.sweep=0;self.mem.forget('animal')
        if m=='attack':
            self.hit_run+=1;self.last_attack=b['ticks']
            if self.chasing:self.prey.after=self.animal_fix
        self.review.observe(self,s,b,m)
        if self.chasing and b['xp']>s['xp'] and b['ticks']-self.last_attack<=80:
            self.pickup=4
        elif self.pickup:
            self.pickup-=1
            if not self.pickup:self.finish(b['ticks'],'loot_checked',40)
        if b['meat']>s['meat']:
            if self.first_meat is None:self.first_meat=b['ticks']
            self.loot+=int(b['meat']-s['meat'])
            self.finish(b['ticks'],'meat',160)
        if m=='chop' and b['coal']>s['coal']:self.pickup=0
    def finish(self,t,reason,cool=72):
        self.review.clear()
        if self.chasing and self.heading is not None:self.resume=3
        caution=self.prey.caution
        self.candidate=None;self.animal_kind='none';self.prey=Track()
        self.prey.caution=caution
        self.next_sweep=t+80 if reason=='lost' else t+240
        self.last_exit=reason;self.animal_fix=None;self.aim_run=0
        self.last_chase=reason;self.rearm=t+cool;self.chasing=False
        self.pickup=0;self.misses=0;self.hit_run=0;self.matches=0
        self.watch=self.track=0
    def detect(self,img):
        rgb=torch.from_numpy(img.copy()).permute(2,0,1)[None].float()/255
        both=self.net(torch.cat((rgb,rgb.flip(3))))
        z=.5*(both[0]+both[1].flip(2))
        prob=z[0].sigmoid()
        result,self.pink,self.pink_center,self.cue=find_target(img,prob.detach().numpy(),
            z[1].clamp(-.2,3).exp().detach().numpy(),self.pose,(self.prey.predict(self.pose['ticks']) or self.animal_fix) if self.chasing else None,self.animal_kind if self.chasing else None)
        from adjust import coat
        from canopy import birch_shape
        supported=(self.intent=='hunt' and self.cue=='coat' and coat(img,result) and not birch_shape(img,result))
        if not supported and self.cue!='pink' and (not self.chasing or self.animal_kind in ('bird','coat')):
            candidate=bird(img)
            if candidate is None:
                weak=small_bird(img)
                if weak:
                    t=self.pose['ticks']
                    pt=project(self.pose,4*weak[1]+2,4*weak[2]+2,weak[3])
                    prev=self.far_bird;self.far_bird=(t,pt)
                    if prev and 0<t-prev[0]<=32 and math.dist(prev[1],pt)<3.8:
                        candidate=(.951,*weak[1:])
            if candidate and (not self.chasing or (self.prey.accept(
                    project(self.pose,4*candidate[1]+2,4*candidate[2]+2,candidate[3]),
                    self.pose['ticks'],False) and not (self.cue=='coat' and result[3]<2.4 and candidate[3]>3.4))):
                result=candidate;self.cue='bird'
        self.sighting=result
        self.cue=self.prey.candidate(self,img)
        if supported and self.cue=='bark':
            pt=project(self.pose,result[1]*4+2,result[2]*4+2,result[3])
            if not self.chasing or self.prey.accept(pt,self.pose['ticks'],True):self.cue='coat'
        if self.cue in ('coat','pink'):
            self.cue=self.prey.classify(self,img,gray_risk(img,result))
            if supported and self.cue=='uncertain_gray':self.cue='coat'
        # The contrast pattern of the workbench can look like a cow or sheep.
        # Veto only coat candidates overlapping our own remembered placement.
        offset=self.pose.get('table_offset')
        if self.cue=='coat' and offset and self.pose['table_near']:
            dx,dy,dz=offset
            span=math.hypot(dx,dz)
            bearing=math.degrees(math.atan2(-dx,dz))
            offset_angle=math.degrees(math.atan2(result[1]*4+2-63.5,31.))
            error=(bearing-self.pose['yaw']-offset_angle+180)%360-180
            if span<2.7 and abs(error)<math.degrees(math.atan2(.95,span))+8:
                self.cue='table'
        if self.rim_blocks and not self.chasing and self.cue in ('pink','coat','bird'):
            point=project(self.pose,result[1]*4+2,result[2]*4+2,result[3])
            if any(end>self.pose['ticks'] and math.dist(point,pt)<3.5 for pt,end in self.rim_blocks):
                self.cue='blocked'
        self.review.check(self,img)
        return result
    def policy(self,obs,s):
        t=s['ticks'];img=obs['pov'];self.pose=s;self.pink=0;self.pink_center=False;self.cue='none'
        self.spare_recipe=None
        self.reason='';self.sensed=False;self.last_chase='';self.rim_side=0
        self.cactus,self.wet,self.deep,self.drop,sand=surfaces(img,s['pitch'])
        if self.wet or s['air']<295:
            self.probe=None;self.bail=[];self.probe_next=max(self.probe_next,t+104)
        fractional=abs(round(s['y'])-s['y'])>.025
        if self.deep and s['y']<62.95:self.waterline=5
        else:self.waterline=max(0,self.waterline-1)
        self.swimming=bool(s['air']<295 or (t-self.last_air<36 and fractional)
                    or (self.wet and fractional and s['y']<63.9 and not self.dug)
                    or (self.waterline and s['y']<62.95 and not self.dug))
        self.edgerun=self.edgerun+1 if self.drop else 0
        if t>=self.deadline-270 and self.chasing:self.finish(t,'sunset')
        inp,bias,phase=super().policy(obs,s)
        mask=inp['mask']
        def prefer(k,why):
            if obs['mask'][I[k]]:
                mask[I[k]]=True
                bias[:]=np.minimum(bias,8.)
                bias[I[k]]=55.;self.scale=.12;self.reason=why
            return inp,bias,phase
        if self.sensed:
            sc,col,row,d=self.sighting
            self.aim=[round(sc,3),col,row,round(d,2)]
        if self.roof_verified or self.inspect:return inp,bias,phase
        # Air and immediate contact outrank loot or mineral signals.
        if self.swimming:
            self.recent_swim+=1;self.day.queue.clear()
            if abs(s['pitch'])>28:return prefer('look_level','swim_level')
            # A stationary camera turn is not a failed swim stroke.
            if self.swim_stuck>=3:
                self.views=[];self.bearing=(s['yaw']+60)%360;self.crossing=10
                return prefer('turn_right_big','swim_turn')
            if s['air']<298 or self.took_hit:
                self.views=[]
                return prefer('forward_jump','surface')
            if self.waterline or self.crossing:
                if not self.crossing:
                    self.views.append((shore_score(img),s['yaw']))
                    if len(self.views)<6:return prefer('turn_right_big','shore_scan')
                    score,self.bearing=max(self.views,key=lambda v:v[0])
                    self.views=[];self.crossing=12
                delta=(self.bearing-s['yaw']+180)%360-180
                if abs(delta)>32:
                    return prefer('turn_right_big' if delta>0 else 'turn_left_big','shore_align')
                self.crossing-=1
                return prefer('forward_jump','surface')
            return prefer('forward_jump','surface')
        self.recent_swim=0;self.views=[];self.crossing=0
        if phase=='shelter':return inp,bias,phase
        if self.danger or self.avoid:
            self.day.queue.clear();self.bypass=0
            return prefer('turn_right_big' if self.avoid>=2 else 'sneak','lava')
        if self.falling and not self.trial:
            return prefer('sneak','fall_brake')
        if s['pitch']<-35 and not self.chasing:
            for key in ('forward','forward_jump','sprint_jump','back'):mask[I[key]]=False
            # Never walk blind, but allow the second stationary swing on the same stem.
            if 'chop' in self.history[-2:] and not (getattr(self,'wood',None) and self.wood.point):
                return prefer('look_level','check_ground')
        if self.cactus or (sand>1200 and self.took_hit and s['air']>=295):
            self.bypass=2
            if self.took_hit or self.history[-1:] in (['forward'],['forward_jump'],['sprint_jump']):
                return prefer('back','cactus_back')
            return prefer('turn_right_big','cactus_turn')
        if self.bypass:
            self.bypass-=1
            return prefer('turn_right_big','clear_path')
        if self.drop and not self.trial and self.day.tunnel is None:
            if self.edgerun>=6 and self.edgerun%6==0:
                return prefer('look_up' if s['pitch']>=0 else 'look_level','inspect_rim')
            mask[I['sprint_jump']]=mask[I['forward_jump']]=mask[I['forward']]=False
            if self.history[-1:] in (['forward'],['forward_jump'],['sprint_jump']):
                return prefer('sneak','edge_brake')
            return prefer('turn_right_big','edge_turn')
        if self.deep and not self.trial:
            if self.history[-6:]==['turn_right_big']*6:
                return prefer('look_up' if s['pitch']>=0 else 'look_level','inspect_bank')
            return prefer('turn_right_big','shore')
        if self.wet:
            mask[I['sprint_jump']]=False
            if self.day.tunnel is not None:self.day.tunnel=None
        if t<self.escape_until and not self.wet:
            if abs(s['pitch'])>17:return prefer('look_level','escape_level')
            if self.escape_until-t>=74:return prefer('turn_right_big','escape_turn')
            return prefer('forward_jump','escape_climb')
        if self.detour:
            return prefer(self.detour.pop(0),'rim_detour')
        if phase=='hunt' and self.sword_moves and not s['wooden_sword'] and not self.ever_held:
            if (s['table_near'] and not self.wet and not self.took_hit and t<self.deadline-500
                    and not self.avoid and not self.drop and not self.falling and s['life']>=10):
                return prefer(self.sword_moves.pop(0),'sword_retry')
            self.sword_moves=[]
        if self.spare_recipe and s['air']>=295 and s['life']>8:
            return prefer(self.spare_recipe,'spare_pick')
        if (self.intent=="hunt" and self.far_bird and self.far_bird[0]==t and t>=self.bird_review and
                phase in ('hunt','torch') and s['wooden_sword'] and not self.trial
                and not (self.wet or self.danger or self.avoid or self.took_hit or self.falling)
                and not self.probe and not self.pickup and t<self.deadline-540
                and (not self.chasing or (self.misses>=2 and not self.hit_run))):
            from tracking import relative,turn15
            a,_=relative(s,self.far_bird[1])
            if abs(a)>14:
                self.bird_review=t+64
                if self.chasing:self.finish(t,'bird_review',0)
                return prefer(turn15(a)+('_big' if abs(a)>42 else ''),'bird_review')
        if self.chasing:
            op,reason=chase(self,s)
            if reason in ('aim','face_path','strike','pursue','refine','close_gap') and not (self.drop or self.deep or self.avoid or self.danger or self.cactus):
                side=self.review.shift(self,s,img)
                if side:return prefer('sneak','birch_'+side)
            self.rim_side=rim(img,s['pitch'])
            if not self.rim_side:self.edge_steps=0
            if self.rim_side and op in ('forward','forward_jump','sprint_jump'):
                if (self.edge_steps<2 and not self.misses and not self.drop and not self.took_hit
                    and not self.falling and not self.wet and self.stable and self.sighting[3]<=4.8
                    and walkable_center(img,s['pitch'])):
                    self.edge_steps+=1
                    return prefer('forward','careful_chase')
                if self.hit_run and not self.misses and self.edge_steps<3 and not self.drop and not self.wet:
                    self.edge_steps+=1
                    return prefer('turn_right' if self.rim_side>0 else 'turn_left','hunt_sidestep')
                side='right' if self.rim_side>0 else 'left'
                if self.animal_fix:
                    self.rim_blocks=[(pt,end) for pt,end in self.rim_blocks if end>t][-3:]
                    self.rim_blocks.append((self.animal_fix,t+360))
                self.finish(t,'rim',96);self.resume=0;self.sweep=0
                self.cliff_until=t+96;self.next_sweep=t+112
                self.mem.forget('animal');self.day.queue.clear();self.day.tunnel=None
                self.probe_next=max(t+280,self.probe_next)
                self.detour=['turn_'+side+'_big','turn_'+side+'_big']
                return prefer('sneak','hunt_brake')
            return prefer(op,reason)
        if self.recheck and phase=='torch':
            x,z,until,left=self.recheck
            self.recheck=None
            if (left and t<=until and t>=self.rearm and t<self.deadline-540 and not self.wet
                and self.sensed and self.cue not in ('blocked','table','uncertain_gray') and not self.probe
                and not s['coal'] and not self.took_hit and not self.day.tunnel):
                self.recheck=(x,z,until,left-1)
                delta=(math.degrees(math.atan2(s['x']-x,z-s['z']))-s['yaw']+180)%360-180
                if abs(delta)>11:
                    op=('turn_left' if delta<0 else 'turn_right')+('_big' if abs(delta)>40 else '')
                else:
                    op='look_down' if left<=3 and -10<=s['pitch']<12 else 'sneak'
                return prefer(op,'recall_animal')
        if phase in ('torch','tools') and self.resume and not self.wet and not s['coal']:
            self.resume-=1
            if s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe':return prefer('equip_pickaxe','resume_pick')
            delta=(self.heading-s['yaw']+180)%360-180
            if abs(delta)>35:return prefer('turn_right_big' if delta>0 else 'turn_left_big','resume_direction')
            self.resume=0
        if phase=='torch' and self.day.scan_note and self.day.scan_note[0]>.82:self.reason='rock'
        if self.trial:self.reason='probe'
        search=self.forage.choose(self,s,img,phase) if self.intent=="explore" else None
        if search:return prefer(*search)
        return inp,bias,phase
