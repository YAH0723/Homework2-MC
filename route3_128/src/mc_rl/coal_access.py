"""Teacher-only access to a previously seen vein. Never target buried resources."""
import math
from dataclasses import dataclass, field
from mc_rl.woodcraft import face_cell, wrap, target_angles
from mc_rl.rock_path import safe_cut, MATERIALS
from mc_rl.terrain import SOLID
from mc_rl.day_safety import stride_risk, _dry_exit
from mc_rl.contact import encounter, STRIDE
from mc_rl.dry_travel import xy, project

def centre(q):
    return tuple(a+.5 for a in q)

def supported(e,s,cell):
    # Do not dig any of the blocks under the player's 0.6-wide footprint.
    x,y,z=cell
    if abs(s['x']-x-.5)<.8 and abs(s['z']-z-.5)<.8 and y<math.floor(s['y']):
        return False
    if not e.terrain:return True
    t=e.terrain
    if any(t.block(x+i,y+j,z+k) in (7,8,12)
           for i,j,k in ((1,0,0),(-1,0,0),(0,0,1),(0,0,-1),(0,1,0),(0,-1,0))):
        return False
    return t.block(x,y+1,z)!=9

@dataclass
class Attempt:
    last:int
    best:float
    cut:tuple=None
    failed:dict=field(default_factory=dict)
    heading:float=None
    visited:set=field(default_factory=set)
    shifted:bool=False

class CoalAccess:
    def __init__(self):
        self.targets={}
        self.lock=None
        self.patch=None
        self.escape_heading=None
        self.stationary_turns=0
        self.last_visit=-1000
        self.last_view=None

    def feedback(self,e,s):
        # Same coordinate keeps its clock across changing camera and recall states.
        if s['coal'] or s['torch'] or e.field.committed:
            self.targets.clear()
            self.lock=self.patch=self.escape_heading=None
            self.stationary_turns=0
            return
        now=e.mem.ticks
        for q,a in list(self.targets.items()):
            if a.cut:
                c,a.cut=a.cut,None
                if e.mem.last_macro=='chop' and e.terrain:
                    if e.terrain.block(*c)==1:
                        a.last=now
                        a.shifted=False
                        a.failed.pop(c,None)
                        if c==q:
                            e.step_note['coal_broken']=q
                            e.field.seams.pop(q,None)
                            if self.lock==q:self.lock=None
                        else:e.step_note['coal_cleared']=c
                    else:
                        a.failed[c]=a.failed.get(c,0)+1
            if q not in e.field.seams and q!=self.lock and now-a.last>800:
                del self.targets[q]

    def direct(self,e,s,ray):
        if ray.get('type')!='coal_ore' or not 0<ray.get('distance',99)<=4:return
        q=face_cell(s,ray)
        if not s['wooden_pickaxe'] or not supported(e,s,q):return
        if q in e.field.fail:return
        if e.terrain:
            a=self.targets.setdefault(q,Attempt(e.mem.ticks,ray['distance']))
            if a.failed.get(q,0)>=2:
                e.field.fail[q]=e.mem.ticks+160
                self.targets.pop(q,None)
                e.field.seams.pop(q,None)
                self.lock=None
                e.step_note['coal_no_break']=q
                return
            if s['hand']=='wooden_pickaxe':
                a.cut=q
                e.step_note['coal_strike']=q
            self.lock=q
        return e.note('采煤','准星已命中煤矿，用木镐开采，下一步检查掉落与库存','chop')

    def safe_stride(self,e,s,angle,jump):
        move='forward_jump' if jump else 'forward'
        pose=dict(s,yaw=s['yaw']+angle)
        return (not stride_risk(e.terrain,pose,move)
                and not encounter(e.terrain,s,angle,STRIDE[move])
                and not e._wet_ahead(s,angle,reach=3.15 if jump else 2.4))

    def reposition(self,e,s,q):
        """Count actual stationary turns over a vein, not each block separately."""
        now=e.mem.ticks
        view=(s['yaw']%360,s['pitch'])
        if (not self.patch or math.dist(q,self.patch[0])>4 or
                math.dist(xy(s),self.patch[1])>.6 or now-self.last_visit>32):
            self.patch=(q,xy(s))
            self.escape_heading=None
            self.stationary_turns=0
        elif now>self.last_visit:
            if e.mem.last_macro.startswith(('turn_','look_')) and view!=self.last_view:
                self.stationary_turns+=1
            elif e.mem.last_macro=='chop':
                self.stationary_turns=0
        self.last_visit,self.last_view=now,view
        if self.stationary_turns<12 or not e.terrain:return
        # Hold one checked escape bearing through camera turns. Advancing to
        # a neighbouring block in the vein must not send us back to the pit.
        e.step_note['ore_stalled_turns']=self.stationary_turns
        options=[]
        for off in range(-165,181,15):
            h=s['yaw']+off
            locked=self.escape_heading is not None and abs(wrap(h-self.escape_heading))<8
            if not _dry_exit(e.terrain,s,off) or not self.safe_stride(e,s,off,False):continue
            end=project(s,off,1.7)
            if e.guard.risk(end,now):continue
            reverse=off==180
            cost=math.dist(end,(q[0]+.5,q[2]+.5))+e.trail_cost(s,off)
            options.append((not locked,cost+(.2 if reverse else abs(off)/120),h,reverse))
        if options and self.stationary_turns<24:
            _,_,h,reverse=min(options)
            self.escape_heading=h
            e.step_note['ore_escape_heading']=h
            op='back' if reverse else (e._turn_towards(s,h) or 'forward')
            return e.note('煤矿脱困','连续转向无位移，沿整步安全的平地换位后再看原矿脉',op)
        # No viable flank or failed translation. Give the exit planner a
        # chance without letting the next block from this vein restart the loop.
        f=e.field
        nearby=[k for k in f.seams if math.dist(k,self.patch[0])<=4]
        for k in nearby:
            f.fail[k]=now+240
            self.targets.pop(k,None)
        self.lock=self.patch=self.escape_heading=None
        e.step_note['ore_pause_area']=nearby
        e.exit_origin=xy(s)
        e.exit_until=now+96
        e.exit_heading=e.exit_goal=None
        e.guard.exits.clear()
        return e.leave_loop(s) or e._break_isolation(s) or e.note('煤矿脱困','没有安全侧路，先停止接近','sneak')

    def shift(self,e,s,q,a):
        # Commit to a reachable stance BEFORE levelling the camera.
        options=[]
        x,y,z=centre(q)
        for cost,d,end in e.goal_strides(s,(x,y,z)):
            if abs(end[1]-s['y'])>1.1 or e.guard.risk((end[0],end[2]),e.mem.ticks):continue
            cell=tuple(map(math.floor,end))
            if (cell[0],cell[2])==(q[0],q[2]):continue
            if not e.terrain.stand(*cell):continue
            if not self.safe_stride(e,s,d,end[1]>s['y']+.4):continue
            heading=s['yaw']+d
            if a.heading is not None and abs(wrap(heading-a.heading))>8:continue
            h=math.hypot(end[0]-x,end[2]-z)
            cost+=abs(h-1.55)+max(0,end[1]-y)+5*(cell in a.visited)
            options.append((cost,heading,end))
        if not options:
            a.heading=None
            return
        _,heading,end=min(options)
        a.heading=heading
        e.step_note.update(coal_stance=end)
        if abs(s['pitch'])>30:
            return e.note('煤矿换位','已选定安全落脚点，先回正再移动','look_level')
        turn=e._turn_towards(s,heading)
        if turn:return e.note('煤矿换位','朝向选定的侧面落脚点',turn)
        a.heading=None
        a.visited.add(e.terrain.start)
        a.shifted=True
        return e.note('煤矿换位','移到侧面后复核原煤矿','forward_jump' if end[1]>s['y']+.4 else 'forward')

    def open_face(self,e,s,q,a,ray):
        if ray.get('hit')!='block' or not 0<ray.get('distance',99)<=4:return
        c=face_cell(s,ray)
        x,y,z=c
        feet=math.floor(s['y'])
        t=e.terrain
        if not t or abs(s['y']-feet)>.12 or not t.stand(*t.start):return
        if c==q or a.failed.get(c,0)>=2:return
        if not supported(e,s,c) or not safe_cut(e,s,c):return
        if ray.get('type') not in MATERIALS.get(t.block(*c),()):return
        # Only a real obstruction between our eye and this ore, never the floor
        # beneath the ore or the support under our own feet.
        eye=(s['x'],s['y']+1.62,s['z'])
        vector=[b-v for v,b in zip(eye,centre(q))]
        along=sum((b-v)*d for v,b,d in zip(eye,centre(c),vector))/sum(d*d for d in vector)
        if not 0<along<1 or math.dist(centre(c),[v+along*d for v,d in zip(eye,vector)])>1.08:return
        if y<feet-1 or y<q[1]:return
        if y<=feet and t.block(x,y-1,z) not in SOLID:return
        if y==feet-1 and not (q[1]<feet-1 and t.block(x,y+1,z)==1):return
        if y<feet and t.block(x,y+2,z)!=1:return
        a.cut=c
        e.step_note.update(coal_cut=c,coal_material=ray['type'])
        if y<=feet:
            return e.note('煤矿阶梯','挖前下方一层，保留脚下支撑，破块后复查高差','chop')
        return e.note('煤矿清障','清除挡住煤矿的方块，重新检查准星','chop')

    def aim(self,e,s,p,q):
        now=e.mem.ticks
        f=e.field
        x,y,z=centre(q)
        yaw,pitch,h=target_angles(x-s['x'],y-s['y'],z-s['z'])
        distance=math.hypot(h,y-s['y']-1.62)
        a=self.targets.setdefault(q,Attempt(now,distance))
        self.lock=q
        if distance<a.best-.35:
            a.last,a.best,a.shifted=now,distance,False
        idle=now-a.last
        e.step_note.update(coal_goal=q,coal_idle=idle,coal_distance=round(distance,2))
        if idle>=320:
            f.fail[q]=now+480
            f.seams.pop(q,None)
            f.returning=self.lock=None
            self.targets.pop(q,None)
            e.step_note['ore_timeout']=q
            return
        ray=p.get('ray') or {}
        if a.heading is not None:
            move=self.shift(e,s,q,a)
            if move:return move
        # A low seam can be outside tool range while its blocking face is
        # within reach. Prefer a verified obstruction over another side step.
        if (distance>3.85 or idle>=80) and abs(wrap(yaw-s['yaw']))<=10 and (
                abs(s['pitch']-pitch)<28 or idle>=40):
            move=self.open_face(e,s,q,a,ray)
            if move:return move
        if idle>=80 and (not a.shifted or idle>=160):
            move=self.shift(e,s,q,a)
            if move:return move
        turn=e._turn_towards(s,yaw)
        if turn:return e.note('确认煤矿','转头确认已暴露的煤矿位置',turn)
        if distance>3.85:
            if e.terrain and not self.safe_stride(e,s,0,False):
                move=self.shift(e,s,q,a)
                if move:return move
            return e.walk(s,p,'接近煤矿','靠近后复核准星与落点')
        if abs(s['pitch']-pitch)<28 or idle>=40:
            move=self.open_face(e,s,q,a,ray)
            if move:return move
        look=e._pitch_towards(s,max(-90,min(90,pitch)),8)
        if look:return e.note('确认煤矿','按锁定煤矿的高度复核遮挡',look)
        move=self.shift(e,s,q,a)
        if move:return move
        # Do not enter the generic walk -> look_level -> aim cycle.
        return e.note('煤矿复核','没有安全落点或可清除方块，原位复查并保留超时计时','sneak')
