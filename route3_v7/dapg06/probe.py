"""Time-limited open trial trench when scanning has not exposed mineable rock."""
import math
from reserve import Skills as Base
from student import I
class Skills(Base):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.probe=None;self.probe_next=0;self.trial=False;self.bail=[]
    def policy(self,obs,s):
        inp,bias,phase=super().policy(obs,s)
        self.trial=False
        def force(k):
            if obs['mask'][I[k]]:
                inp['mask'][I[k]]=True;bias[I[k]]=44.;self.scale=.15
        t=s['ticks']
        if self.danger or self.avoid or s['air']<290 or s['life']<8:
            self.probe=None; self.bail=[]
            return inp,bias,phase
        if phase=='shelter':
            # A two-block shaft leaves the avatar's head in the placement cell.
            # Equip the pick above stone, then retry regular digging instead of
            # spamming placement. Keep the original roof check after placement.
            if not self.roof_verified and not self.inspect and self.depth<2.8:
                if s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe' and self.history[-3:].count('equip_pickaxe')<2:
                    force('equip_pickaxe')
                elif self.depth>=1.9 and self.history[-6:].count('dig_down')<5:
                    force('dig_down')
                elif self.depth>=1.9 and self.failed_caps>=2:
                    force('chop' if s['pitch']>75 else 'dig_down')
            return inp,bias,phase
        if phase!='torch' or s['coal'] or s['torch'] or s['hand']!='wooden_pickaxe' or t>=11000:
            self.probe=None;self.bail=[]
            return inp,bias,phase
        note=self.day.scan_note
        if not note:return inp,bias,phase
        if self.bail:
            force(self.bail.pop(0));return inp,bias,phase
        if self.probe is None:
            if (max(self.entry['ticks']+1200,self.probe_next)<=t<9900 and
                abs(s['y']-round(s['y']))<.02 and self.stable and
                self.day.tunnel is None and note[0]<.65 and s['food']>=12):
                self.probe=(t,s['x'],s['y'],s['z'],s['cobblestone'])
            else:return inp,bias,phase
        start,x,y,z,c=self.probe
        self.trial=True
        depth=y-s['y']
        if (t-start>1420 or depth>3.1 or t>=10500 or math.hypot(s['x']-x,s['z']-z)>8
                or (t-start>600 and s['cobblestone']==c and depth<.5)):
            self.probe=None;self.probe_next=t+950;self.day.tunnel=None
            self.bail=['turn_right_big']*3+['forward_jump']*4
            force('look_level' if s['pitch'] else self.bail.pop(0));return inp,bias,phase
        if note[1]>.64 and note[0]>.50 and s['pitch']<=60:
            force('forward' if self.history[-1:]==['chop'] else 'chop')
            return inp,bias,phase
        # Clear a short staircase one block ahead, never aim directly underfoot.
        # Alternate shoulder and foot levels after reaching rock or depth three.
        if not hasattr(self,'plan') or not self.plan or self.plan_id!=start:
            self.plan_id=start
            self.plan=[0,'chop',30,'chop']
            if depth<2.7 and s['cobblestone']==c:self.plan.extend([60,'chop'])
            self.plan+=['forward']
        while self.plan:
            v=self.plan[0]
            if isinstance(v,str):
                force(self.plan.pop(0));break
            if abs(s['pitch']-v)<8:self.plan.pop(0);continue
            if v==0 and abs(s['pitch'])>16:force('look_level')
            else:force('look_down' if s['pitch']<v else 'look_up')
            break
        return inp,bias,phase
