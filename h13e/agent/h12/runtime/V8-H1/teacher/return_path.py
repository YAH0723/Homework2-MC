"""Backtrack toward earlier surface observations without reading blocks."""
import math
from tracking import relative,turn15
from landmarks import wrap
class ReturnPath:
    def __init__(self):
        self.points=[]
        self.index=None
        self.no_move=0
        self.bans=[]
        self.plan=[]
        self.last_sky=-999
        self.last_pos=None
        self.progress=0
        self.detours=0
        self.started=None
    def observe(self,s,b,op,why):
        if b['sky'] and not b['sealed'] and b['air']>=295:
            self.last_sky=b['ticks']
        if self.started is None and not b['sealed']:
            pos=(b['x'],b['z'],b['y'])
            if not self.points or math.dist(pos,self.points[-1])>=1.15:
                self.points.append(pos)
                if len(self.points)>220:self.points.pop(0)
        if not why.startswith('exit_'):return
        if op in ('forward','forward_jump'):
            moved=math.hypot(b['x']-s['x'],b['z']-s['z'])
            # A jump against a wall gains height for a frame without advancing.
            self.no_move=self.no_move+1 if moved<.32 else 0
            if self.no_move>=2:
                self.bans.append((s['yaw'],b['ticks']+140))
                self.bans=self.bans[-6:]
                self.no_move=0
                self.detours+=1
                self.plan=['back']+['turn_right_big']*(1+self.detours%3)+['forward_jump','forward']
    def route(self,s,active,uphill=None):
        t=s['ticks']
        if not active or (s['sky'] and not uphill):
            self.started=None;self.index=None;self.plan=[];self.no_move=0
            return
        if self.started is None:
            self.started=t;self.index=len(self.points)-1;self.detours=0;self.bans=[]
            self.last_pos=(s['x'],s['z']);self.progress=t
        if math.dist(self.last_pos,(s['x'],s['z']))>3:
            self.last_pos=(s['x'],s['z']);self.progress=t
        elif t-self.progress>170:
            self.progress=t;self.index-=2
            self.detours+=1
            self.plan=['back','turn_right_big','turn_right_big','forward_jump','forward_jump']
        if abs(s['pitch'])>20:return 'look_level','exit_level'
        if self.plan:
            op=self.plan[0]
            if op.startswith('forward') and any(end>t and abs(wrap(s['yaw']-angle))<29 for angle,end in self.bans):
                return 'turn_right_big','exit_avoid_wall'
            return self.plan.pop(0),'exit_detour'
        if uphill:
            a,d=relative(s,uphill)
            if any(end>t and abs(wrap(a+s['yaw']-angle))<29 for angle,end in self.bans):
                self.plan=['forward_jump','forward_jump']
                return 'turn_right_big','exit_avoid_wall'
            if abs(a)>19:return turn15(a)+('_big' if abs(a)>42 else ''),'exit_align'
            return 'forward_jump','exit_uphill'
        while self.index>=0:
            point=self.points[self.index]
            a,d=relative(s,point)
            if d<1.45 or (point[2]<s['y']-2.5 and d<3):
                self.index-=1;continue
            if any(end>t and abs(wrap(a+s['yaw']-angle))<29 for angle,end in self.bans):
                self.index-=1;continue
            if abs(a)>29:
                return turn15(a)+('_big' if abs(a)>43 else ''),'exit_align'
            return ('forward_jump' if point[2]>s['y']+.25 or self.no_move else 'forward'),'exit_walk'
        # If a fall made the route irrecoverable, alternate short moves and turns.
        if any(end>t and abs(wrap(s['yaw']-angle))<29 for angle,end in self.bans):
            return 'turn_right_big','exit_avoid_wall'
        if self.no_move:return 'forward_jump','exit_climb'
        return 'forward','exit_search'
