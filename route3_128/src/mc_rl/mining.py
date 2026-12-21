"""Teacher-only mining: choose a visible connected face, cut a level 1x2 drift."""
from dataclasses import dataclass, field
from collections import Counter
from mc_rl.woodcraft import face_cell
from mc_rl.outcrop import patches
import math

# The grid uses +z for yaw 0 and -x for yaw 90. Only visible cells
# participate in resource selection. Local collision tests use cell().
AXES = ((0, 1, 0), (-1, 0, 90), (0, -1, 180), (1, 0, -90))
SOFT = ('leaves', 'dirt', 'sand')
HARD = ('stone', 'coal_ore')


def dark(s):
    if 'view_brightness' not in s:
        return s['light'] < 5
    mean, bright = s['view_brightness']
    return mean < 18 and bright < 30


def dist(a,b):
    return math.hypot(a[0]-b[0],a[2]-b[2])


def point(s):
    return s['x'],s['y'],s['z']


def facing(x,z):
    return math.degrees(math.atan2(-x,z))


@dataclass
class Drift:
    entry: tuple
    yaw: int
    stage: str = 'approach'
    start: tuple = None
    entry_offset: float = 0.
    exit_reason: str = ''
    depth: float = 0.
    shoulder: tuple = None
    retries: int = 0
    realigning: str = ""
    idle: int = 0
    best: float = math.inf
    area_reason: str = ''
    area_side: int = 1
    area_tries: Counter = field(default_factory=Counter)
    area_back: int = 0
    def along(self,s):
        a=math.radians(self.yaw)
        return (s['z']-self.entry[2])*math.cos(a)-(s['x']-self.entry[0])*math.sin(a)


def face(s, visible, retired, failed=(), accessible=None):
    """At least four connected exposed stone cells, including a vertical pair.
    Select an accessible side, favouring a straight and close approach."""
    feet=math.floor(s['y'])
    candidates=[]
    for patch,pairs in patches(visible,minimum=4):
        for x,y,z in pairs:
            if not feet<=y<=feet+1:continue
            entry=(x+.5,y,z+.5)
            if entry in failed or any(dist(entry,k)<6 for k in retired): continue
            dx,dz=entry[0]-s['x'],entry[2]-s['z']
            for vx,vz,yaw in AXES:
                along=dx*vx+dz*vz
                side=abs(dx*vz-dz*vx)
                if along<.55 or side>along+0.2: continue
                if any(visible.get((x-vx,h,z-vz),1) not in (1,3,4,9) for h in (y,y+1)):
                    continue
                if accessible and not accessible(x-vx,y,z-vz):continue
                score=math.hypot(dx,dz)+side+1.6*(y-feet)-.035*min(len(patch),25)
                candidates.append((score,entry,yaw))
    return Drift(*min(candidates)[1:]) if candidates else None


class Mining:
    def reset_mine(self):
        self.wall=None
        self.retired=[]
        self.bad_entries=set()
        self.stone_target = self.pending_sample = None
        self.stone_samples = {}  # exact failed cell -> cooldown, never a radius
        self.probe_origin = None
        self.probe_count = self.probe_deadline = 0
        self.align_visits = Counter()
        self.cover_target = None
        self.cover_until = 0
        self.mine_reason=''

    def _finish_mine(self,s,reason):
        w=self.wall
        # Only retire the whole neighbourhood after a completed probe.
        local = not (reason.startswith(('实际画面变黑','已有照明材料','到达选址时间')))
        if local:
            self.bad_entries.add(w.entry)
            self.step_note['skip_portal']=w.entry
        else:
            self.retired.append(w.entry)
            # A dark, explored drift includes its side walls, not just the
            # portal. Sample the walked axis; never blacklist an actual vein.
            if reason.startswith('实际画面变黑') and w.start and w.depth>=6:
                a=math.radians(w.yaw)
                axis=[(w.start[0]-math.sin(a)*d,w.start[1],w.start[2]+math.cos(a)*d)
                      for d in range(4,int(w.depth)+1,4)]
                self.retired.extend(axis)
                self.step_note['spent_drift']=axis
                self.probe_origin=None
        self.mine_reason=reason
        self.wall=None
        self.lane=(w.yaw+90)%360
        self.travel=0
        self.queue.clear()
        self.escape_yaw=None
        self.track.steps.clear()
        self.blocked=0
        if local:
            # Keep adjacent vertical pairs available before ordinary exploration.
            self.lane=None
            return self.note('换入口',reason+'，仅排除此入口，复查相邻石面','look_level' if abs(s['pitch'])>8 else 'sneak')
        if s['hand']=='wooden_pickaxe':
            return self.note('收镐',reason+'，收起木镐','equip_pickaxe')
        return self.note('换石壁',reason+'，标记旧入口，转向下一片','turn_right_big')

    def _retreat(self,s,reason):
        w=self.wall
        w.stage='return'
        w.exit_reason=reason
        if w.start is None or w.along(s)<=w.entry_offset+.3:
            return self._finish_mine(s,reason)
        if (self.mem.last_macro=='back' and self.blocked>=2) or self.hazard(s,180):
            return self._finish_mine(s,reason+'，退路受阻，交给避障')
        turn=self._turn_towards(s,w.yaw)
        if turn: return self.note('退出石壁','对齐原隧道方向',turn)
        if abs(s['pitch'])>10: return self.note('退出石壁','回正后沿隧道退回','look_level')
        return self.note('退出石壁',reason+'，沿原路后退到入口','back')

    def _realign(self,s,reason):
        w=self.wall
        # A failed side aim must relinquish the camera until recovery ends.
        w.shoulder=None
        w.realigning=reason
        if w.retries>=2:
            return self._retreat(s,reason+'，两次换位后仍未打通')
        turn=self._turn_towards(s,w.yaw)
        if turn:return self.note('矿洞纠偏','转回巷道轴线再检查后路',turn)
        w.retries+=1
        w.realigning=''
        w.idle=0
        self.blocked=0
        self.step_note['mine_retry']=w.retries
        # Never back into a drop or liquid. Reapproach from a better angle.
        if self.terrain:
            path,bad=self.terrain.straight(s,w.yaw+180,2.1,{})
            if path and not bad and all(c[1]==self.terrain.start[1] for c in path):
                if w.depth<.3:
                    w.stage='approach'
                    w.best=math.inf
                return self.note('矿洞纠偏',reason+'，退一步再对准入口','back')
        return self.note('矿洞纠偏',reason+'，后路不安全，保持原位复核','look_level' if abs(s['pitch'])>8 else 'sneak')

    def _side_cut(self,s,ray):
        w=self.wall
        x,y,z=w.shoulder
        self.step_note['widen_target']=w.shoulder
        dx,dz=x+.5-s['x'],z+.5-s['z']
        turn=self._turn_towards(s,facing(dx,dz))
        if turn:return self.note('对准侧壁','面向卡住身体的相邻列',turn)
        h=math.hypot(dx,dz)
        target=0 if y>math.floor(s['y']) else math.degrees(math.atan2(1.05,h))
        look=self._pitch_towards(s,target,8)
        if look:return self.note('对准侧壁','对准侧面上格或下格，避开地板',look)
        if (ray.get('type') in HARD+SOFT and 0<ray.get('distance',99)<=4
                and face_cell(s,ray)==w.shoulder):
            return self.note('扩挖矿洞','准星复核侧壁，拓宽入口和采光面，保留地板','chop')
        return self._realign(s,'侧壁准星未命中目标')

    def _widen(self,s,ray,vx,vz):
        # A one-block lane fits the 0.60-wide player only when centred.
        # Leave a 0.05 margin. Inspect both shoulder and foot clearance
        # along the next stride. Where possible widen the mouth for daylight.
        w=self.wall
        cx,cz=math.floor(s['x']),math.floor(s['z'])
        off=(s['x']-cx-.5)*vz-(s['z']-cz-.5)*vx
        self.step_note['lane_error']=round(abs(off),4)
        required=abs(off)>.15
        # Even when centred, open the mouth wider as daylight drops.
        dim=s.get('view_brightness',(255,255))[0]<58 and w.depth<3
        if not (required or self.blocked or w.retries or dim):return
        sign=1 if off>=0 else -1
        y=math.floor(s['y'])
        for k in (1,2,3):
            x,z=cx+vx*k+sign*vz,cz+vz*k-sign*vx
            d=(x+.5-s['x'])*vx+(z+.5-s['z'])*vz-.5
            if d>2.25:break
            if self.cell(s,x,y-1,z) in (None,0,1,7,8,12):
                if required:return self._realign(s,'侧边缺少安全支撑')
                return
            for j in (y+1,y):
                block=self.cell(s,x,j,z)
                if block==1:continue
                if (block not in (3,4,5,6,9) or self.cell(s,x,j+1,z)==9 or
                    any(self.cell(s,x+a,j+b,z+c) in (7,8,12)
                        for a,b,c in ((0,1,0),(1,0,0),(-1,0,0),(0,0,1),(0,0,-1)))):
                    if required:return self._realign(s,'侧面不可安全扩大')
                    return
                w.shoulder=(x,j,z)
                return self._side_cut(s,ray)
        if required:self.step_note['wide_clear']=True

    def _area(self,s,p,reason=None):
        """Fan out on both sides, then repeat from the previous safe stance."""
        w=self.wall
        if reason:
            w.stage='area'
            w.area_reason=reason
            self.step_note['area_begin']=reason
        if dark(s):return self._retreat(s,'实际画面变黑，停止侧挖')
        if abs(s['y']-w.start[1])>.6:return self._retreat(s,'偏离矿道高度')
        a=math.radians(w.yaw)
        dx,dz=round(math.cos(a)),round(math.sin(a))  # left
        cx,y,cz=map(math.floor,point(s))
        ray=p.get('ray') or {}
        # Only exposed stone can be selected. Re-evaluate after every cut.
        # Check clearance around the chosen cell using the collision grid.
        for sign in (w.area_side,-w.area_side):
            for k in (1,2,3,4):
                x,z=cx+sign*dx*k,cz+sign*dz*k
                h=math.hypot(x+.5-s['x'],z+.5-s['z'])
                if h>4.35:break
                if any(self.cell(s,x,j,z) in (None,0,7,8,12) for j in (y,y+1)):break
                for j in (y+1,y):
                    q=(x,j,z)
                    if self.field.places.get(q)!=5 or w.area_tries[q]>=12:continue
                    if self.cell(s,x,j+1,z) in (None,0,9):continue
                    if any(self.cell(s,x+i,j+b,z+c) in (None,0,7,8,12)
                           for i,b,c in ((0,1,0),(1,0,0),(-1,0,0),(0,0,1),(0,0,-1))):continue
                    side='左' if sign==1 else '右'
                    w.area_side=sign
                    self.step_note.update(area_side=side,area_target=q,area_cause=w.area_reason)
                    w.area_tries[q]+=1
                    # Actual hit wins over quantized angle estimates.
                    if (ray.get('type')=='stone' and 0<ray.get('distance',99)<=4.5
                            and face_cell(s,ray)==q):
                        return self.note('区域侧挖',w.area_reason+'，开挖'+side+'壁，保留原路和地板','chop')
                    turn=self._turn_towards(s,facing(x+.5-s['x'],z+.5-s['z']))
                    if turn:return self.note('检查侧壁',w.area_reason+'，转向'+side+'侧石面',turn)
                    target=0 if j>y else min(75,math.degrees(math.atan2(1.1,max(.25,h-.35))))
                    look=self._pitch_towards(s,target,8)
                    if look:return self.note('检查侧壁','对准'+side+'壁，复核准星高度',look)
                    w.area_tries[q]=12
                    self.step_note['area_miss']=q
                if any(self.cell(s,x,j,z)!=1 for j in (y,y+1)):break
        if w.along(s)<=w.entry_offset+.3:
            return self._finish_mine(s,w.area_reason+'，两侧可达石面已检查')
        turn=self._turn_towards(s,w.yaw)
        if turn:return self.note('矿道换位','两侧复查完毕，对齐原路',turn)
        if abs(s['pitch'])>10:return self.note('矿道换位','回正后检查退路','look_level')
        if self.mem.last_macro=='back' and self.approach.note.get('stride')=='blocked':w.area_back+=1
        else:w.area_back=0
        path,bad=self.terrain.straight(s,w.yaw+180,2.1,{})
        if bad or not path or w.area_back>=2 or any(c[1]!=self.terrain.start[1] for c in path):
            return self._finish_mine(s,'退路不稳，交还避障')
        return self.note('矿道换位','沿原路退一段，再检查两侧石壁','back')

    def _bore(self,s,p):
        w=self.wall
        ray=p.get('ray') or {}
        if w.stage=='return':return self._retreat(s,w.exit_reason)
        if w.stage=='area':return self._area(s,p)
        if w.realigning:return self._realign(s,w.realigning)
        # A broken block is progress even when drops are still out of reach.
        progress=self.approach.note.get('block_removed')
        if w.stage=='approach':
            d=dist(point(s),w.entry)
            if d<w.best-.15:w.best=d;progress=True
        elif w.along(s)>w.entry_offset+w.depth+.15:
            progress=True
        if w.shoulder and self.cell(s,*w.shoulder)==1:
            self.step_note['widen_open']=w.shoulder
            w.shoulder=None
            progress=True
        if progress:
            w.idle=0
            self.blocked=0
        w.idle+=1
        if w.idle>32:return self._realign(s,'较长时间没有开挖或接近进展')
        if self.blocked>=2:return self._realign(s,'前进受阻，重新检查站位')
        if w.stage=='approach':
            dx,dz=w.entry[0]-s['x'],w.entry[2]-s['z']
            axial=-w.along(s)
            side=abs(dx*math.cos(math.radians(w.yaw))+dz*math.sin(math.radians(w.yaw)))
            if axial<.45 or abs(w.entry[1]-s['y'])>1.6:
                return self._finish_mine(s,'石壁入口不可达')
            # This is the reach for starting excavation, never walking
            # clearance. _widen checks the swept lane before every stride.
            if axial>2.5 or side>.48 or abs(s['y']-w.entry[1])>.25:
                turn=self._turn_towards(s,facing(dx,dz))
                if turn:return self.note('锁定石壁','转向已选的连片石壁入口',turn)
                if self.hazard(s):return self._finish_mine(s,'入口前方临水或有落差')
                if abs(s['pitch'])>15:return self.note('锁定石壁','回正观察入口','look_level')
                if w.entry[1]-s['y']>.5 and self.column(s)[3]!=1:
                    return self.note('锁定石壁','登上入口前的一级台阶','forward_jump')
                return self.note('锁定石壁','接近已选的石壁入口','forward')
            w.start=point(s)
            w.entry_offset=w.along(s)
            w.stage='drive'
            self.queue.clear()
            self.escape_yaw=None
        if dark(s):return self._retreat(s,'实际画面变黑，尚未见煤')
        if abs(s['y']-w.start[1])>.6:
            return self._retreat(s,'偏离原高度或通道受阻')
        if w.shoulder:return self._side_cut(s,ray)
        turn=self._turn_towards(s,w.yaw)
        if turn:return self.note('锁定石壁','保持开挖轴线，朝入口正面转向',turn)
        w.depth=max(w.depth,w.along(s)-w.entry_offset)
        # Inspect the nearest obstructing column. Do not let walk() jump
        # onto an uncut lower block. Never dig the floor.
        a=math.radians(w.yaw)
        vx,vz=round(-math.sin(a)),round(math.cos(a))
        cx,cz=math.floor(s['x'])+.5,math.floor(s['z'])+.5
        for k in range(1,5):
            x,z=cx+vx*k,cz+vz*k
            d=(x-s['x'])*vx+(z-s['z'])*vz-.5
            low,high=(self.cell(s,x,s['y']+h,z) for h in (0,1))
            if None in (low,high) or low in (7,8) or high in (7,8):
                return self._retreat(s,'通道前方出现液体或未知边界')
            if high!=1 or low!=1:break
            if d<2.1 and self.cell(s,x,s['y']-1,z) in (1,7,8):
                return self._area(s,p,'前方没有安全地板')
        else:
            return self._area(s,p,'正面已打通')
        if d>2.0:
            move=self._widen(s,ray,vx,vz)
            if move:return move
            if abs(s['pitch'])>10:return self.note('平挖推进','回正视角，复核上下两格','look_level')
            return self.note('平挖推进','上下两格已清空，同高度向前走','forward')
        top=high!=1
        # Aim at the near vertical face, including when flush against a wall.
        target=0 if top else min(75,math.degrees(math.atan2(1.05,max(.25,d))))
        look=self._pitch_towards(s,target,8)
        if look:return self.note('对准石壁','对准头部高度' if top else '上格已通，瞄准脚前下格',look)
        material=ray.get('type')
        dep=ray.get('distance',99)
        yhit=s['y']+1.62-math.sin(math.radians(s['pitch']))*dep
        if self.grid is not None and d<=2:
            block_y=math.floor(s['y'])+int(top)
            if any(self.cell(s,x+i,block_y+j,z+k) in (7,8) for i,j,k in
                   ((0,1,0),(1,0,0),(-1,0,0),(0,0,-1),(0,0,1))):
                return self._retreat(s,'石壁紧邻液体，退出换区')
        if material in HARD+SOFT and dep<=4 and yhit>math.floor(s['y'])+.07:
            level='头部上格' if top else '脚前下格'
            return self.note('试挖石壁' if material in HARD else '清障',
                             '水平隧道，清理'+level+'，保留地板','chop')
        if not top and s['pitch']>0:
            return self.note('对准石壁','准星偏向地面，抬高复核','look_up')
        return self._retreat(s,'前方没有可安全开挖的表面')

    def confirm_probe(self,s,mem,cleared):
        self.stone_samples={q:t for q,t in self.stone_samples.items() if t>mem.ticks}
        if (mem.ticks>=self.probe_deadline or s['coal'] or s['torch']
                or not s['wooden_pickaxe'] or self.wall or dark(s)):
            self.probe_origin=None
            self.probe_count=0
        pending,self.pending_sample=self.pending_sample,None
        if pending is None or mem.last_macro!='chop':return
        cell,verified=pending
        self.stone_target=None
        if cleared and verified and self.cell(s,*cell)==1:
            self.step_note['probe_removed']=cell
            self.align_visits.clear()
            if not (dark(s) or s['coal'] or s['torch'] or not s['wooden_pickaxe'] or self.wall):
                self.probe_origin=cell
                self.probe_count+=1
                self.probe_deadline=mem.ticks+128
                self.step_note['probe_run']=self.probe_count
        elif self.cell(s,*cell)==5 or not verified:
            self.stone_samples[cell]=mem.ticks+96
            self.step_note['probe_failed']=cell

    def _extend_probe(self,s,p):
        """Continue from the last verified break, not a remembered underground vein."""
        origin=self.probe_origin
        if not origin or self.swimming or self.landing or self.wall:return
        if self.field.committed or s['life']<=10 or self.guard.visible:return
        self.step_note['probe_from']=origin
        move=self._try_stone(s,p,ray_only=True,continuing=True)
        if move:return move
        # May have exposed a new side face, even without four visible blocks.
        # A valid axial opening can use the existing two-high drive and retreat.
        y=math.floor(s['y'])
        choices=[]
        for cell,v in self.field.places.items():
            x,j,z=cell
            if (v!=5 or j not in (y,y+1) or cell in self.stone_samples
                    or math.dist(cell,origin)>3.5):continue
            entry=(x+.5,y,z+.5)
            if entry in self.bad_entries:continue
            for vx,vz,yaw in AXES:
                ax=(x+.5-s['x'])*vx+(z+.5-s['z'])*vz
                side=abs((x+.5-s['x'])*vz-(z+.5-s['z'])*vx)
                if not (.55<=ax<=6 and side<=.48):continue
                if self.guard.risk((x+.5,z+.5),self.mem.ticks):continue
                if not self.terrain.stand(x-vx,y,z-vz):continue
                if self.cell(s,x,j+1,z) in (0,7,8,9,None):continue
                if any(self.cell(s,x+i,j,z+k) in (7,8,12) for i,k in ((1,0),(-1,0),(0,1),(0,-1))):continue
                choices.append((ax+side,entry,yaw))
        if choices:
            _,entry,yaw=min(choices)
            self.wall=Drift(entry,yaw)
            self.step_note['probe_drift']=entry
            self.probe_origin=None
            self.queue.clear()
            self.escape_yaw=None
            return self._bore(s,p)
        move=self._try_stone(s,p,continuing=True)
        if move:return move
        self.step_note['probe_end']='无安全可见续挖面'
        self.probe_origin=None
        self.probe_count=0

    def _uncover_stone(self,s,p,cell):
        """Only follow a stone confirmed by a ray. Remove loose cover top first."""
        from mc_rl.rock_path import clear_path, safe_cut
        from mc_rl.woodcraft import target_angles
        x,y,z=cell
        now=self.mem.ticks
        t=self.terrain
        if (not t or self.swimming or self.landing or self.guard.visible or s['life']<=10
                or self.field.committed or not s['wooden_pickaxe'] or dark(s)
                or not t.stand(*t.start) or abs(t.start[1]-s['y'])>.12
                or (x,z)==(t.start[0],t.start[2]) or not t.start[1]<=y<=t.start[1]+1
                or t.block(*cell)!=5 or math.hypot(x+.5-s['x'],z+.5-s['z'])>2.55):
            self.cover_target=None
            return
        if self.cover_target!=cell:
            self.cover_target=cell
            self.cover_until=now+240
        top=y
        while t.block(x,top+1,z)==9:
            top+=1
        # Never open liquid pockets, unstable stacks or an unobserved ceiling.
        safe=(now<self.cover_until and t.block(x,top+1,z)==1
              and all(t.block(x+i,h,z+j) not in (0,7,8,12)
                      for h in range(y,top+1) for i,j,_ in AXES))
        if safe and top>y:
            target=(x,top,z)
            if safe_cut(self,s,target):
                move=clear_path(self,s,target)
                if move:
                    self.step_note['cover_top']=target
                    self.step_note['covered_stone']=cell
                    return self.note('清理沙壁','先从顶层清理松沙，逐块复查支撑与邻水',move)
        if safe and top==y:
            ray=p.get('ray') or {}
            if (ray.get('type')=='stone' and 0<ray.get('distance',99)<4
                    and face_cell(s,ray)==cell):
                self.cover_target=None
                return self._try_stone(s,p,ray_only=True)
            yaw,pitch,_=target_angles(x+.5-s['x'],y+.5-s['y'],z+.5-s['z'])
            move=self._turn_towards(s,yaw) or self._pitch_towards(s,pitch,8)
            if move:return self.note('复查石面','沙层已清，重新确认原石面',move)
        self.cover_target=None
        self.stone_samples[cell]=now+160
        self.step_note['cover_refused']=cell

    def _try_stone(self, s, p, *, ray_only=False, continuing=False):
        """Test a single exposed block before navigation treats it as a wall."""
        if not s['wooden_pickaxe'] or dark(s):
            return None
        feet = math.floor(s['y'])
        def fresh(q):
            cell=tuple(map(math.floor,q))
            if cell in self.stone_samples:return False
            if continuing:return math.dist(cell,self.probe_origin)<=3.5
            return all(dist(q,c)>.8 for c in self.bad_entries) and all(
                dist(q, entry) >= 6 for entry in self.retired)

        ray = p.get('ray') or {}
        r = ray.get('distance', 99)
        aimed = None
        if ray.get('type') == 'stone' and 0 < r <= 7:
            yaw, pitch = map(math.radians, (s['yaw'], s['pitch']))
            along = (r + .025) * math.cos(pitch)
            y = s['y'] + 1.62 - (r + .025) * math.sin(pitch)
            hit = (s['x'] - along * math.sin(yaw), y, s['z'] + along * math.cos(yaw))
            # Near the bottom edge, require both the real ray and a stone cell
            # on the wall at foot level. Preserve the floor (feet-1) in all cases.
            cell=face_cell(s,ray)
            low_edge=(continuing and self.cell(s,*cell)==5 and cell[1]==feet and y>feet)
            if (feet+.08<y or low_edge) and y<=feet+3 and abs(s['pitch'])<=55 and fresh(hit) and cell not in self.stone_samples:
                a,b,c=face_cell(s,ray)
                if self.cell(s,a,b+1,c)==9 and not self.wall and self.exit_origin is None:
                    return self._uncover_stone(s,p,cell)
                # A remembered wall cannot authorise cutting the floor,
                # a block holding sand, or the side of a liquid pocket.
                if (b>=feet and (a,c)!=(math.floor(s['x']),math.floor(s['z']))
                        and self.cell(s,a,b+1,c) not in (7,8,9)
                        and all(self.cell(s,a+i,b,c+j) not in (7,8)
                                for i,j in ((1,0),(-1,0),(0,1),(0,-1)))):
                    aimed = hit

        # RayObservation already rejects out-of-reach blocks. Use the same
        # reach as the game, including diagonal hits slightly over four.
        if aimed is not None:
            # The shared equipment guard may replace this with equip_pickaxe.
            # Only retire the sample after a real chop, never on a proposal.
            self.stone_target = aimed
            if s['hand'] == 'wooden_pickaxe':
                self.pending_sample = (cell,self.cell(s,*cell)==5)
                self.aim_log = dict(ray)  # preserve the pre-strike ray if the adapter reuses its dict
            self.step_note['probe_cell']=cell
            if continuing:
                return self.note('连续挖石','上块已破，准星确认新石面，继续向内挖','chop')
            return self.note('零散试挖', '准星确认裸石，破块后检查煤和后方石面', 'chop')

        if ray_only:return None
        # Current camera observations only. No stale or underground targets.
        visible = [(x+.5, y+.5, z+.5) for (x,y,z), v in p.get('observed', {}).items()
                   if v == 5 and feet <= y <= feet+2 and fresh((x+.5,y+.5,z+.5))]
        if not visible:
            self.stone_target = None
            return None
        if self.stone_target in visible:
            target = self.stone_target
        else:
            target = min(visible, key=lambda q:(dist(point(s), q), q))
        self.stone_target = target
        dx, dz = target[0]-s['x'], target[2]-s['z']
        h = math.hypot(dx,dz)
        key = (tuple(map(math.floor,target)), round(s['x'],1), round(s['z'],1),
               round(s['yaw']%360), round(s['pitch']))
        self.align_visits[key] += 1
        if h < .2 or self.align_visits[key] > 2:
            self.stone_samples[key[0]]=self.mem.ticks+96
            self.stone_target = None
            return None
        turn = self._turn_towards(s, facing(dx,dz))
        if turn:
            return self.note('对准裸石','转向视野里的零散石块',turn)
        if h > 3.8:
            if self.grid is not None and not self.blocked and not self.hazard(s) and not self._wet_ahead(s):
                return self.walk(s,p,'靠近裸石','石面尚远，先接近再复核准星')
        else:
            look = self._pitch_towards(s,math.degrees(math.atan2(s['y']+1.62-target[1],h)),8)
            if look:
                return self.note('对准裸石','只调整俯仰角，确认是石头再切镐',look)
        return None

    def prospect(self,s,p,*,stone_only=False):
        ray=p.get('ray') or {}
        self.mine_reason=''
        if not stone_only:
            strike=self.field.access.direct(self,s,ray)
            if strike:return strike
        # Search only observed surfaces. No scan of the unfiltered ore grid.
        if self.wall and self.wall.stage=='return':return self._bore(s,p)
        if self.grid is not None and not stone_only:
            move=self.field.closest_ore(self,s,p)
            if move:return move
        if self.wall:
            return self._bore(s,p)
        # Direct coal and active tunnels retain priority. A retreat also
        # owns the interval between routes, not only the cached fork path.
        if self.exit_origin is not None and not self.landing:
            self.cover_target=self.stone_target=None
            self.probe_origin=None
            move=self.leave_loop(s)
            if move:return move
            if self.exit_origin is not None:
                return self._break_isolation(s) or self.explore_route(s,p,'撤离换位')
        if self.cover_target:
            move=self._uncover_stone(s,p,self.cover_target)
            if move:return move
        if self.probe_origin:
            move=self._extend_probe(s,p)
            if move:return move
        if self.field.outcrops.sites and self.landing:
            move=self.relocate(s,'离岸','先走出水边，再找干地入口')
            if move:return move
        if self.grid is not None:
            visible=p.get('observed',{})
            stones={k:v for k,v in self.sight.around.items() if v==5}
            stones.update(visible)
            site=self.field.outcrops.select(self,s)
            # A shoreline face needs a walkable entry. Terrain is used
            # only for footing, never as a source of unobserved resources.
            def accessible(x,y,z):
                return (not self.guard.risk((x+.5,z+.5),self.mem.ticks)
                        and self.terrain.stand(x,y,z))
            candidate=face(s,stones,self.retired,self.bad_entries,accessible if site else None)
            if site and candidate and dist(point(s),candidate.entry)>3.8:
                # Keep using dry strides until the face can be approached locally.
                candidate=None
            if candidate and site and dist(candidate.entry,site)<=6:
                self.step_note['rock_found']=site
            if site and (not candidate or dist(candidate.entry,site)>6):
                # A valid local drift still wins. Otherwise a real stone
                # hit wins over walking back to a speculative remembered site.
                # A stone obstructing the intended stride is priced with detours.
                # Other exposed samples keep their ordinary opportunistic probe.
                heading=facing(site[0]-s['x'],site[2]-s['z'])
                _,problem=self.terrain.straight(s,heading,1.85,{})
                if problem!='wall' and self.guard.exits.mode!='rock':
                    move=self._try_stone(s,p,ray_only=True)
                    if move:return move
                move=self.field.outcrops.resume(self,s)
                if move:return move
            if candidate:
                self.wall=candidate
                self.queue.clear()
                self.escape_yaw=None
                return self._bore(s,p)
        move = self._try_stone(s,p)
        if move:
            return move
        if s['hand']=='wooden_pickaxe':
            return self.note('收镐','离开采掘面，平时空手移动','equip_pickaxe')
        return self.teacher.travel(s) or self.field.frontier(self,s,p) or self.explore_route(s,p,'搜索煤矿')

