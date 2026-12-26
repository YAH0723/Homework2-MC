import math,numpy as np,torch,mine
from ore import Ore

class Day:
    def __init__(self):
        self.model=mine.load()
        self.ore=Ore()
        self.ore.load_state_dict(torch.load('ore.pt',map_location='cpu',weights_only=True))
        self.ore.eval()
        self.queue=[]; self.still=0; self.last_escape=-999; self.tries=0
        self.last_ore=-999;self.tunnel=None;self.digcount=0;self.scan_note=None
        self.lit=False;self.pending=None;self.fail=0;self.bri=0;self.cool=0
    def observe(self,s,b,m):
        move=np.hypot(b['x']-s['x'],b['z']-s['z'])
        self.still=self.still+1 if move<.15 and m in ('forward_jump','forward','sprint_jump') else 0
        if m=='place_torch':self.pending=(b['ticks'],s['torch'],self.bri)
        if m=='chop':self.digcount+=1
        if b['coal']>s['coal']:self.tunnel=None
    def lighting(self,s,bright,score):
        if self.pending:
            tick,count,base=self.pending
            if s['ticks']-tick<80:return 'sneak'
            self.pending=None
            if s['torch']<count and (s['light']>1 or bright>base+10):
                self.lit=True
            else:self.fail+=1
        if self.lit or self.fail>=3:return 'sneak'
        if not s['torch']:
            if s['coal'] and s['stick']:return 'craft_torch'
            return 'sneak'
        if s['pitch']<-59:return 'look_level'
        if self.fail and s['pitch']>40:return 'look_level'
        # Choose support near the foot instead of the cell occupied by the head.
        def gap(angle):
            a=math.radians(angle)
            return min(((1-s[k]%1) if v>0 else s[k]%1)/abs(v) for v,k in [(-math.sin(a),'x'),(math.cos(a),'z')] if abs(v)>1e-6)
        angles=[a for a in range(-165,181,15) if gap(s['yaw']+a)>=.50]
        if angles and 0 not in angles:
            angle=min(angles,key=lambda a:abs(a))
            return 'turn_left' if angle<0 else 'turn_right'
        if self.fail and getattr(self,'last_try',0)!=self.fail:
            self.last_try=self.fail
            return 'turn_right_big'
        self.bri=bright
        return 'place_torch'
    def escape(self,s):
        if self.still>=5 and not self.queue:
            self.tries+=1;self.still=0;self.tunnel=None
            side='turn_left_big' if self.tries%2 else 'turn_right_big'
            self.queue=['back',side,'forward_jump','forward_jump','forward']
        if self.queue:return self.queue.pop(0)
    def plan(self,s,rgb,vec,hist,phase):
        self.scan_note=None
        if phase=='shelter':
            self.queue.clear();return None,None
        if s['air']<285:return 'forward_jump',None
        if s['food']<16 and s['meat']:return ('eat' if s['hand'] in ('mutton','chicken','beef','porkchop','rabbit') else 'equip_meat'),None
        if phase=='hunt':
            op=self.escape(s)
            if op:return op,None
            if s['wooden_sword'] and s['table_near'] and not s['wooden_pickaxe'] and s['stick']>=3 and s['planks']>=3:
                return 'craft_pickaxe',None
            return None,None
        if phase=='tools':
            op=self.escape(s)
            if op:return op,None
            near=s['table_near'];table=near or s['crafting_table']
            need=3+2*(s['stick']<3)+4*(not table)
            if s['planks']+4*s['log']>=need:
                if s['planks']<need:return 'craft_planks',None
                if s['stick']<3:return 'craft_stick',None
                if not table:return 'craft_table',None
                if near:return 'craft_pickaxe',None
                if hist[-4:].count('place_table')<2:return 'place_table',None
            return None,None
        if phase!='torch':return None,None
        ray,scores=mine.scan(self.model,rgb,vec)
        if s['coal']:
            if s['stick']:return 'craft_torch',scores
            if s['planks']>=2:return 'craft_stick',scores
            if s['log']:return 'craft_planks',scores
            return None,scores
        if s['hand']!='wooden_pickaxe' and s['wooden_pickaxe']:return 'equip_pickaxe',scores
        op=self.escape(s)
        if op:return op,scores
        # Estimate nearby directions entirely from crops of the public RGB frame.
        pts=[(0,0),(-9,0),(9,0),(0,-9),(0,9),(-18,0),(18,0)]
        patches=np.stack([rgb[56+y:72+y,56+x:72+x] for x,y in pts])
        prob=self.ore(torch.from_numpy(patches)).softmax(1).detach().numpy()
        rock=.5*(1-prob[:,0])+.5*(1-ray[:,0])
        coal=prob[:,2]
        j=int(coal.argmax())
        self.scan_note=[round(float(rock[0]),3),round(float(coal[0]),3),j,round(float(coal[j]),3)]
        look=['chop','turn_left','turn_right','look_up','look_down','turn_left','turn_right']
        self.cool=max(0,self.cool-1)
        if self.tunnel is not None:
            x,z,depth_tick=self.tunnel
            if (np.hypot(x-s['x'],z-s['z'])>=6 or self.digcount>=14 or s['ticks']-depth_tick>1200 or s['ticks']>11000):
                self.tunnel=None;self.cool=22
                self.queue=['turn_right_big']*2+['forward']*4
                return 'turn_right_big',scores
        if s['pitch']>48 or s['pitch']<-32:return 'look_level',scores
        if self.cool:return 'forward_jump',scores
        if hist[-1:]==['chop'] and (self.last_ore>=s['ticks']-80 or rock[0]<.35):
            return 'forward',scores
        if hist[-5:].count('chop')>=3:return 'forward_jump',scores
        if coal[0]>.56 and rock[0]>.48:
            self.last_ore=s['ticks'];return 'chop',scores
        if coal[j]>.75 and rock[j]>.55 and hist[-4:].count(look[j])<2:return look[j],scores
        if rock[0]>.82 and -16<=s['pitch']<=32:
            if self.tunnel is None:
                self.tunnel=s['x'],s['z'],s['ticks'];self.digcount=0
            if hist[-1:]==['chop']:
                return ('look_down' if s['pitch']<13 else 'look_level'),scores
            if hist[-2:]==['chop','look_level']:return 'forward',scores
            return 'chop',scores
        if s['pitch']>30:return 'look_level',scores
        if self.tunnel and s['stuck']>=2 and s['pitch']<25:
            return 'look_down',scores
        return None,scores
