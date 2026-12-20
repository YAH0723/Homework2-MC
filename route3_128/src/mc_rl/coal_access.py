"""Teacher-only access to a previously seen vein. Never target buried resources."""
import math
from dataclasses import dataclass, field
from mc_rl.woodcraft import face_cell, wrap, target_angles
from mc_rl.rock_path import safe_cut, MATERIALS
from mc_rl.terrain import SOLID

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

    def feedback(self,e,s):
        # Same coordinate keeps its clock across changing camera and recall states.
        if s['coal'] or s['torch'] or e.field.committed:
            self.targets.clear()
            self.lock=None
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

    def shift(self,e,s,q,a):
        # Commit to a reachable stance BEFORE levelling the camera.
        options=[]
        x,y,z=centre(q)
        for cost,d,end in e.goal_strides(s,(x,y,z)):
            if abs(end[1]-s['y'])>1.1 or e.guard.risk((end[0],end[2]),e.mem.ticks):continue
            cell=tuple(map(math.floor,end))
            if (cell[0],cell[2])==(q[0],q[2]):continue
            if not e.terrain.stand(*cell):continue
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
