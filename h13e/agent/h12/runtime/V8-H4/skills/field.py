"""Bounded manoeuvres using RGB, motion and the student's clock."""
import math
from collections import deque
import numpy as np
from landmarks import wrap
from tracking import relative,turn15
from rescue import Rescue
from frontier import Frontier

def turn(a):
    return turn15(a)+('_big' if abs(a)>41 else '')

class Field:
    def __init__(self):
        self.recent=deque(maxlen=110);self.rescue=Rescue()
        self.frontier=Frontier()
        self.blocked=0;self.overhead=[];self.clear_due=0
        self.dry_run=0;self.burn=0;self.last_burn=-999
        self.bank_steps=0
    def observe(self,b,s,r,m):
        blocked=(b.reason=='bank_detour' and m=='back' and b.moved<.16
                 and abs(s['y']-r['y'])<.08 and b.chasing and not b.hit_run)
        self.bank_steps=self.bank_steps+1 if blocked else 0
        self.rescue.observe(b,s,r,m)
        self.frontier.observe(s,r)
        self.frontier.progress(b,s,r,m)
        self.recent.append((r['x'],r['z'],int(b.wet),m))
        if m in ('forward','forward_jump','sprint_jump'):
            self.blocked=self.blocked+1 if b.moved<.25 else 0
        elif b.moved>.55:self.blocked=0
    def step(self,b,s,img,phase,action):
        t=s['ticks'];pitch=s['pitch']
        self.frontier.tick(b,s)
        aid=self.rescue.step(b,s,phase)
        if aid:return aid
        if phase=='shelter':return
        if b.drop or b.deep or b.wet or b.swimming or b.cactus or b.avoid or b.danger or b.falling:
            self.frontier.unsafe(s)
        if b.danger:
            self.last_burn=t;self.burn=7;self.overhead=[]
            return 'turn_right_big','lava'
        if self.burn and t-self.last_burn<170 and not b.swimming:
            if b.wet or b.drop or b.cactus or self.blocked>=2:
                self.blocked=0
                return 'turn_right_big','leave_lava'
            if abs(pitch)>20:return 'look_level','leave_lava'
            self.burn-=1
            return 'forward_jump','leave_lava'
        if b.cactus or b.avoid:return
        if (self.frontier.until and b.wet and not (b.swimming or b.drop or b.deep or b.falling)
                and not b.trial and not b.probe and not b.return_until and s['air']>=298
                and not b.took_hit and not b.field.rescue.relocate and b.escape_until<=t):
            if self.bank_steps>=4 and b.chasing and not b.hit_run and b.reason=='bank_detour':
                if b.animal_fix:
                    b.rim_blocks=b.rim_blocks[-3:]+[(b.animal_fix,t+280)]
                b.finish(t,'bank_blocked',96);b.mem.forget('animal')
                b.sweep=b.resume=self.bank_steps=0;b.recheck=None
                return 'turn_right_big','bank_release'
            if (not b.chasing and b.reason in ('','rock','land_walk') and
                    sum(w for _,_,w,_ in list(self.recent)[-10:])>=5):
                return 'turn_right_big','bank_scan'
        if b.swimming or b.wet or b.drop or b.deep or b.falling:
            self.overhead=[];return
        route=self.frontier.evacuate(b,s,img,phase) if b.intent=='explore' else None
        if route:
            b.trial=False
            return route
        if phase=='torch' and not b.trial and not b.chasing and abs(pitch)>34 and b.reason in ('','rock','settle_view'):
            return 'look_level','wall_level'
        if t>=b.deadline-270 or b.chasing or b.trial or b.reason.startswith(('ore_','vein_','make_light','recall_animal')):return
        if (phase in ('tools','hunt') and b.short(s,phase) and
            (b.reason.startswith('collect_') or b.reason in ('abandon_target','break_tilt') or
             (b.tree and b.tree[0]=='trunk' and b.tree[1][3]<4.3 and
              b.reason in ('tree_aim','tree_align','cut_tree')))):
            self.overhead=[];self.blocked=0
            self.frontier.reset(t+112)
            return
        if self.overhead:
            op=self.overhead.pop(0)
            if op=='look_level' and abs(pitch)<1:return
            return op,'clear_overhead'
        if phase in ('tools','hunt') and b.short(s,phase) and t>=self.clear_due:
            if self.blocked>=3 and ('forward_jump' in b.history[-5:]) and abs(pitch)<33:
                self.clear_due=t+380;self.blocked=0
                self.overhead=['look_up']*max(0,round((pitch+75)/15)-1)+['chop','chop','look_level','look_level','forward_jump']
                return 'look_up','clear_overhead'
        # A complete spin with no movement is not progress. Commit to a dry view.
        tail=list(self.recent)[-12:]
        if len(tail)==12 and sum(m.startswith('turn_') for _,_,_,m in tail)>=9 and all(
                math.hypot(x-s['x'],z-s['z'])<.65 for x,z,_,_ in tail):
            self.recent.clear();b.sectors=[];b.route=None;b.sweep=0
            b.mem.forget('tree');b.mem.forget('animal')
            if abs(pitch)>18:return 'look_level','break_spin'
            return 'forward_jump','break_spin'
        if b.reason=='tree_clear' and b.history[-2:]==['chop','chop']:
            return 'back','tree_reposition'
        return self.frontier.step(b,s,img,phase) if b.intent=='explore' else None
