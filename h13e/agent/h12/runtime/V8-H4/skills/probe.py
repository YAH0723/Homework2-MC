"""Time-limited open trial trench when scanning has not exposed mineable rock."""
from excavate import Excavation
from reserve import Skills as Base
from student import I
class Skills(Base):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.mine=Excavation()
        self.probe=None;self.probe_next=0;self.trial=False;self.bail=[]
    def policy(self,obs,s):
        self.mine.cut=None
        self.day.digging=self.probe is not None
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
        if self.intent not in ('find_wall','mine') or phase!='torch' or s['coal'] or s['torch'] or s['hand']!='wooden_pickaxe':
            self.probe=None;self.bail=[]
            return inp,bias,phase
        note=self.day.scan_note
        if not note:return inp,bias,phase
        if self.recheck and self.recheck[2]>=t and self.recheck[3] and self.sensed and not self.probe:
            return inp,bias,phase
        if self.ore_track.collect or (self.ore_track.aim is not None and t<=self.ore_track.until):
            # Do not start additional wall attempts during a confirmed lock.
            return inp,bias,phase
        if self.bail:
            force(self.bail.pop(0));return inp,bias,phase
        if self.probe is None and self.day.queue and note[0]<.76:return inp,bias,phase
        op=self.mine.action(self,s,obs['pov'])
        if op:
            self.trial=True
            force(op)
        return inp,bias,phase
