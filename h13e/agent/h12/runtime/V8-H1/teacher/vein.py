"""Short local search after picking up the first coal. No block or entity queries."""
import math
from landmarks import wrap
from excavate import material

class Vein:
    def __init__(self):
        self.origin=None;self.anchor=None;self.stop='';self.end=0
        self.face=None;self.index=0;self.cuts=0;self.turns=0
        self.pause=False;self.after=False;self.collect=0
        self.active=False;self.total=0
    def observe(self,b,s,r,macro):
        if macro=='chop' and b.reason=='ore_break':
            self.face=(s['ticks'],s['x'],s['z'],s['yaw'],s['pitch'])
        gain=max(0,int(r['coal']-s['coal']))
        if not gain:return
        self.total+=gain
        if r['coal']>=2:
            self.active=False;self.stop='two';b.ore_track.clear();return
        if r['torch'] or self.origin is not None:return
        self.origin=(r['x'],r['y'],r['z'])
        self.anchor=s['yaw']
        if self.face:
            t,x,z,yaw,pitch=self.face
            if r['ticks']-t<=680 and math.hypot(x-r['x'],z-r['z'])<3.5:
                # Revisit the face which was actually struck, even if pickup
                # happened some distance away while facing another direction.
                dist=1.7*math.cos(math.radians(pitch))
                dx=x-r['x']-math.sin(math.radians(yaw))*dist
                dz=z-r['z']+math.cos(math.radians(yaw))*dist
                if math.hypot(dx,dz)>.45:self.anchor=math.degrees(math.atan2(-dx,dz))
        self.active=True;self.end=min(b.deadline-680,r['ticks']+800)
        b.ore_track.clear();b.ore_track.retry=0
        b.probe=None;b.bail=[];b.day.queue.clear();b.day.tunnel=None
    def finish(self,b,reason):
        self.active=False;self.stop=reason;b.ore_track.clear()
    def step(self,b,s,img):
        if not self.active:return
        if s['coal']>=2 or s['torch'] or not s['coal']:return self.finish(b,'inventory')
        if s['ticks']>=self.end:return self.finish(b,'sunset' if self.end==b.deadline-680 else 'timeout')
        if (b.took_hit or b.danger or b.avoid or b.swimming or b.deep or b.drop or b.cactus or
            b.wet or b.falling or s['life']<10 or s['air']<298 or s['food']<10 or not s['wooden_pickaxe']
            or math.dist((s['x'],s['y'],s['z']),self.origin)>3.3 or abs(s['y']-self.origin[1])>1.05
            or img[40:92,36:92].mean()<15):
            return self.finish(b,'safety')
        if s['hand']!='wooden_pickaxe':return 'equip_pickaxe','vein_pick'
        if self.after:
            self.after=False
            return 'sneak','vein_settle'
        # Confirm visible ore even during local sampling. Look twice from a
        # fixed pose for fresh candidates. Let the crack frame expire first.
        op=b.ore_track.step(b,s,img)
        if op:
            self.pause=False
            if op[0]=='chop':self.cuts+=1
            return op
        if b.ore_raw and not self.pause:
            self.pause=True
            return 'sneak','vein_check'
        self.pause=False
        if self.collect:
            self.collect-=1
            if abs(s['pitch'])>30:return 'look_level','vein_level'
            if b.stable and b.blocked<1:return 'forward','vein_collect'
        # Clear a short head/foot pair, then sample the adjacent faces.
        # Cap the sweep even when nearby rock continues indefinitely.
        pattern=[(0,0),(0,45),(-30,0),(30,0),(0,-15),(-30,30),(30,30),(0,15)]
        if self.index>=len(pattern) or self.cuts>=8 or self.turns>=36:return self.finish(b,'sweep')
        yaw,pitch=pattern[self.index]
        delta=wrap(self.anchor+yaw-s['yaw']);dy=pitch-s['pitch']
        if abs(delta)>7.6:
            self.turns+=1
            return ('turn_right' if delta>0 else 'turn_left')+('_big' if abs(delta)>48 else ''),'vein_face'
        if abs(dy)>7.6:
            self.turns+=1
            if pitch==0 and abs(dy)>20:return 'look_level','vein_level'
            return ('look_down' if dy>0 else 'look_up'),'vein_face'
        self.index+=1
        stone,_,_,_=material(img)
        if stone and b.stable:
            self.cuts+=1;self.after=True
            if self.index in (2,4,7,8):self.collect=2
            return 'chop','vein_sample'
        return 'sneak','vein_check'
