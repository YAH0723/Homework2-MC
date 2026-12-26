"""Short visual tracks and bounded actions. All inputs are public student observations."""
import math
import numpy as np
from landmarks import project,wrap

def relative(s,point):
    x,z=point[0]-s['x'],point[1]-s['z']
    return wrap(math.degrees(math.atan2(-x,z))-s['yaw']),math.hypot(x,z)

def turn15(delta):
    return 'turn_right' if delta>0 else 'turn_left'

def reverses(history,op):
    inverse={'turn_left':'turn_right','turn_right':'turn_left','look_up':'look_down','look_down':'look_up'}
    return bool(history and history[-1]==inverse.get(op))

def sight_pixel(delta):
    return 63.5+31*math.tan(math.radians(np.clip(delta,-61,61)))

class WoodTrack:
    def __init__(self):
        self.reset()
    def reset(self):
        self.lock=None;self.lock_tick=-1000;self.align=0
        self.point=None;self.pick_steps=0;self.cut_start=-1000;self.root_cut=False
        self.chain=0;self.last_gain=-1000;self.last_stem=-1000
    def expected(self,s):
        if not self.lock or s['ticks']-self.lock_tick>160:return None
        a,d=relative(s,self.lock)
        if d<.65 or abs(a)>64:return None
        return sight_pixel(a)
    def accept(self,s,kind,hit):
        if not hit:return False
        _,u,v,d=hit
        pos=project(s,u,v,d)
        if self.lock and s['ticks']-self.lock_tick<120:
            old,_=relative(s,self.lock);new,_=relative(s,pos)
            if abs(wrap(new-old))>31 and abs(u-64)>12:return False
            if kind=='crown' and s['ticks']-self.last_stem<24:return False
            pos=tuple(.65*a+.35*b for a,b in zip(self.lock,pos))
        if kind=='trunk':self.last_stem=s['ticks']
        self.lock=pos;self.lock_tick=s['ticks']
        return True
    def observe(self,s,b,reason,tree):
        self.align=self.align+1 if reason in ('tree_align','tree_aim','tree_face','remember_turn') else 0
        if reason=='cut_tree':
            if not self.chain:
                d=tree[1][3] if tree else 2.
                self.point=project(s,63.5,63.5,max(1.35,min(3.8,d)))
                self.cut_start=s['ticks'];self.root_cut=False
            self.chain+=1
            self.pick_steps=0
        elif reason.startswith('collect_'):
            self.pick_steps+=1
            self.chain=2
        elif self.point:
            self.point=None;self.chain=0
        if b['log']>s['log']:
            self.point=None;self.chain=0;self.last_gain=b['ticks'];self.pick_steps=0
    def collect(self,s,kind,hit,blocked,wet):
        if not self.point:return None
        pitch=s['pitch'];n=self.pick_steps
        if self.chain==1 and kind=='trunk' and abs(hit[1]-64)<7 and abs(hit[2]-64)<8:
            return 'chop','cut_tree'
        if wet or n>=8 or s['ticks']-self.cut_start>312:
            self.point=None;self.chain=0;return None
        if pitch<-12 or pitch>43:return 'look_level','collect_level'
        a,d=relative(s,self.point)
        if n<3 and d>1.3 and abs(a)>19:return turn15(a),'collect_face'
        if pitch<13 and n>=1:return 'look_down','collect_ground'
        if self.root_cut and n>=3 and kind=='trunk' and abs(hit[1]-64)<8 and abs(hit[2]-64)<10 and not self.root_repeat:
            self.root_repeat=True
            return 'chop','collect_stump'
        if blocked and not self.root_cut and n>=2:
            # A lower log can block the path to a drop. Clear it only with
            # current visual support, and only once per pickup attempt.
            if kind=='trunk' and abs(hit[1]-64)<8 and abs(hit[2]-64)<11:
                self.root_cut=True;self.root_repeat=False
                return 'chop','collect_stump'
        if n>=4 and d<1.2:return ('sneak' if n==4 else 'back'),'collect_check'
        if n>=5 and d>2.6 and abs(a)>90:
            self.point=None;self.chain=0;return None
        return ('forward_jump' if blocked else 'forward'),'collect_move'
