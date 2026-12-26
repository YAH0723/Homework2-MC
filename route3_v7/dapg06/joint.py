"""Interruptible search, hunt, loot, and mining with a non-negotiable sunset cutoff."""
import numpy as np,torch,math
from probe import Skills as Base
from student import I
from hunt import find_target,chase,update
from landmarks import project
from terrain_guard import surfaces,shore_score

class Skills(Base):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.chasing=False;self.chase_start=0;self.misses=0;self.rearm=0;self.matches=0
        self.sighting=(0.,15,15,0.);self.sensed=False;self.pickup=0
        self.swimming=False;self.wet=False;self.swim_stuck=0;self.last_air=-1000
        self.reason='';self.swim_turn=0;self.bypass=0;self.dry_until=0
        self.jump_block=0;self.took_hit=False;self.heading=None;self.resume=0
        self.mining_start=None;self.last_chase='';self.recent_swim=0;self.dune_turn=-1000
        self.hit_run=0;self.moved=0.;self.loot=0
        self.views=[];self.crossing=0;self.bearing=None;self.edgerun=0;self.waterline=0
        self.falling=False
        self.animal_fix=None;self.pink=0;self.pink_center=False
        self.last_side=1;self.aim_run=0;self.last_attack=-10000;self.last_exit=''
        self.pose=None
        self.cue=self.animal_kind='none';self.candidate=None
        self.sweep=0;self.next_sweep=0;self.last_seen=-999;self.last_view=(0.,0.,4.)
    def observe(self,s,b,m):
        super().observe(s,b,m)
        self.took_hit=b['life']<s['life']-.2
        self.falling=s['y']-b['y']>1.45
        self.moved=math.hypot(s['x']-b['x'],s['z']-b['z'])
        if self.swimming:
            self.swim_stuck=self.swim_stuck+1 if self.moved<.32 and b['y']<=s['y']+.10 else 0
        else:self.swim_stuck=0
        if b['air']<299:self.last_air=b['ticks']
        self.aim_run=self.aim_run+1 if self.reason=='aim' else 0
        if m=='attack':
            self.hit_run+=1;self.last_attack=b['ticks']
        if self.chasing and b['xp']>s['xp'] and b['ticks']-self.last_attack<=80:
            self.pickup=4
        elif self.pickup:
            self.pickup-=1
            if not self.pickup:self.finish(b['ticks'],'loot_checked',40)
        if b['meat']>s['meat']:
            self.loot+=int(b['meat']-s['meat'])
            self.finish(b['ticks'],'meat',160)
        if m=='chop' and b['coal']>s['coal']:self.pickup=0
    def finish(self,t,reason,cool=72):
        if self.chasing and self.heading is not None:self.resume=3
        self.candidate=None;self.animal_kind='none'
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
            z[1].clamp(-.2,3).exp().detach().numpy(),self.pose,self.animal_fix if self.chasing else None)
        return result
    def select_day(self,obs,s):
        t=s['ticks']
        if not s['wooden_sword'] and not (self.ever_held or s['torch'] or s['coal']):return 'hunt'
        # Craft next to the table before departing, including when an animal is visible.
        near_recipe=(s['table_near'] and s['stick']>=3 and (s['planks']>=3 or s['log'])
                     and not s['wooden_pickaxe'] and self.history[-4:].count('craft_pickaxe')<2)
        if s['wooden_sword'] and near_recipe and not s['coal'] and not s['torch']:return 'hunt'
        if s['coal'] and not s['torch']:
            if self.chasing:self.finish(t,'coal')
            return 'torch'
        can_chase=(s['wooden_sword'] and self.loot<2 and s['meat']<2 and t<self.deadline-270
                   and not self.danger and not self.avoid and not self.swimming and not self.cactus
                   and not self.drop and not self.deep and s['air']>=295 and s['life']>6)
        if not can_chase and self.chasing:self.finish(t,'safety')
        if can_chase:
            score,col,row,dist=self.detect(obs['pov'])
            self.sensed=True;self.sighting=(score,col,row,dist)
            if update(self,s):return 'hunt'
        if s['torch']:return 'survive_day'
        if not s['wooden_pickaxe']:return 'tools'
        if self.mining_start is None:self.mining_start=t
        return 'torch'
    def policy(self,obs,s):
        t=s['ticks'];img=obs['pov'];self.pose=s;self.pink=0;self.pink_center=False;self.cue='none'
        self.reason='';self.sensed=False;self.last_chase=''
        self.cactus,self.wet,self.deep,self.drop,sand=surfaces(img,s['pitch'])
        if self.wet or s['air']<295:
            self.probe=None;self.bail=[];self.probe_next=max(self.probe_next,t+460)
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
            if s['air']>=298 and self.waterline and self.swim_stuck<3:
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
            if self.swim_stuck>=3:self.views=[];self.crossing=0
            if self.swim_stuck>=3 and self.swim_stuck%6 in (3,4):
                return prefer('turn_right_big','swim_turn')
            if self.swim_stuck>=2 and s['air']>290 and self.history[-14:].count('chop')==0 and not self.deep:
                return prefer('chop','clear_bank')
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
            if self.history[-2:].count('chop')>=1:return prefer('look_level','check_ground')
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
        if self.chasing:
            return prefer(*chase(self,s))
        if phase in ('torch','tools') and self.resume and not self.wet and not s['coal']:
            self.resume-=1
            if s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe':return prefer('equip_pickaxe','resume_pick')
            delta=(self.heading-s['yaw']+180)%360-180
            if abs(delta)>35:return prefer('turn_right_big' if delta>0 else 'turn_left_big','resume_direction')
            self.resume=0
        if phase=='torch' and self.day.scan_note and self.day.scan_note[0]>.82:self.reason='rock'
        if self.trial:self.reason='probe'
        return inp,bias,phase
