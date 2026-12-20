"""Remember only connected, already exposed stone. Never walk to a wet viewpoint."""
import math
from mc_rl.woodcraft import wrap
from mc_rl.rock_path import approach

# Visible stair faces often touch along an edge. Do not bridge a gap
# or connect two stones meeting only at a single corner.
NEIGHBOURS=tuple((i,j,k) for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1)
                 if 0<i*i+j*j+k*k<=2)

def patches(places,minimum=6,*,include_flat=False):
    remaining={q for q,v in places.items() if v==5}
    while remaining:
        todo=[remaining.pop()]
        cells=set(todo)
        while todo:
            x,y,z=todo.pop()
            for i,j,k in NEIGHBOURS:
                q=x+i,y+j,z+k
                if q in remaining:
                    remaining.remove(q)
                    cells.add(q)
                    todo.append(q)
        pairs=[q for q in cells if (q[0],q[1]+1,q[2]) in cells]
        if len(cells)>=minimum and (pairs or include_flat):
            yield cells,pairs

def flat(a,b):
    return math.hypot(a[0]-b[0],a[2]-b[2])

class Outcrops:
    def __init__(self):
        self.sites={}
        self.cool={}
        self.target=None
        self.best=math.inf
        self.since=None
        self.inspected=None
        self.stride=None

        self.last_tick=None
        self.work_credit=0
        self.last_cut=None

    def work_clock(self,e,s,before,ray,cleared):
        """Do not charge verified mining work to the return-to-rock walking timer."""
        now=e.mem.ticks
        dt=0 if self.last_tick is None else max(0,now-self.last_tick)
        self.last_tick=now
        if self.target is None or self.since is None or not before:return
        cut=self.last_cut
        self.last_cut=None
        hit=(ray or {}).get('type') in ('stone','coal_ore') or (cut and e.mem.last_macro in ('chop','equip_pickaxe'))
        gained=any(s.get(k,0)>before.get(k,0) for k in ('cobblestone','coal'))
        if (cleared and hit) or gained:
            self.since=now
            self.anchor=None
            self.stalls=self.work_credit=0
            self.recovery_until=-1
            e.step_note['rock_progress']='破块' if cleared and hit else '拾取'
        elif (hit and e.mem.last_macro in ('equip_pickaxe','chop')) or (cut and e.mem.last_macro.startswith(('turn_','look_'))):
            # One equip and two strikes at most without real progress.
            credit=min(dt,112-self.work_credit)
            self.work_credit+=credit
            self.since+=credit
            if self.anchor is not None:self.anchor_tick+=credit
            if credit:e.step_note['rock_work_ticks']=credit

    def discard(self,e,key,reason):
        self.sites.pop(key,None)
        self.cool[key]=e.mem.ticks+800
        if key==self.target:
            self.target=None
            if e.guard.exits.mode=='rock':e.guard.exits.clear()
        e.step_note['rock_release']=(key,reason)

    def observe(self,e,s,places):
        now=e.mem.ticks
        if s['coal'] or s['torch'] or e.field.committed:
            self.sites.clear()
            self.target=None
            return
        self.cool={a:t for a,t in self.cool.items() if t>now}
        for a,(t,_) in list(self.sites.items()):
            if now-t>4200 or any(flat(a,b)<6 for b in e.retired):
                self.discard(e,a,'过期或已采探')
        if e.wall:return
        for cells,pairs in patches(places,include_flat=True):
            if not pairs:
                # A broad lower shelf is a waypoint only. Descend using
                # supported strides and look for a side face, never dig down.
                low=[q for q in cells if 2<=math.floor(s['y'])-q[1]<=5]
                if len(low)<6 or len({q[0] for q in low})<2 or len({q[2] for q in low})<2:continue
                pairs=[(x,y+1,z) for x,y,z in low]
            x,y,z=min(pairs,key=lambda q:(abs(q[1]-s['y'])+math.hypot(q[0]+.5-s['x'],q[2]+.5-s['z']),q))
            site=(x+.5,y,z+.5)
            if any(flat(site,b)<6 for b in (*self.cool,*e.retired)):continue
            key=next((b for b in self.sites if flat(site,b)<6 and abs(b[1]-y)<=4),None)
            if key is None:
                key=site
                origin='水域' if e.swimming or e.landing else ('追猎' if e.prey else '行进')
                e.step_note.setdefault('rock_saved',[]).append((site,len(cells),origin))
            self.sites[key]=(now,len(cells))
        if self.sites:e.step_note['rock_memory']=len(self.sites)

    def select(self,e,s):
        if not self.sites:return
        now=e.mem.ticks
        if (e.swimming or e.landing or e.wall or e.guard.visible or now<e.guard.escape_until
                or e.field.committed or s['life']<=10 or not s['wooden_pickaxe']):return
        safe=[a for a in self.sites if not e.guard.risk((a[0],a[2]),now)]
        if not safe:return
        if self.target not in safe:
            here=(s['x'],s['y'],s['z'])
            self.target=min(safe,key=lambda a:(math.dist(a,here),a))
            self.best=math.inf
            self.since=None
            self.inspected=self.stride=None
            self.anchor=None
            self.recovery_until=-1
            self.stalls=0
        return self.target

    def resume(self,e,s):
        site=self.select(e,s)
        if not site:return
        now=e.mem.ticks
        x,y,z=site
        dx,dz=x-s['x'],z-s['z']
        dist=math.hypot(dx,dz)
        e.step_note.update(rock_return=site,rock_range=round(dist,2))
        dy=abs(y-s['y'])
        range3=math.hypot(dist,dy)
        e.step_note['rock_height']=round(y-s['y'],2)
        if range3<self.best-.30 or self.since is None:
            self.best,self.since=range3,now
            self.work_credit=0
            self.stalls=0
        if now-self.since>=(112 if range3<4 else 256):
            self.discard(e,site,'未找到安全入口或无法接近')
            return
        here=(s['x'],s['z'])
        if self.anchor is None or math.dist(self.anchor,here)>.65:
            self.anchor,self.anchor_tick=here,now
        if now-self.anchor_tick>=40 and now>=self.recovery_until:
            # Bound turns even when the planner alternates left and right.
            self.stalls+=1
            self.stride=None
            if self.stalls>=3:
                self.discard(e,site,'换位两次仍无法靠近，暂存冷却')
                return
            self.recovery_until=now+48
            e.guard.exits.clear()
        recovery=now<self.recovery_until
        if recovery:e.step_note['rock_escape']=self.stalls
        yaw=math.degrees(math.atan2(-dx,dz))
        angle=wrap(yaw-s['yaw'])
        turn=e._turn_towards(s,yaw)
        # Price the direct obstruction and walkable detours to the SAME site.
        # Keep that plan during a turn; recheck its next edge before acting.
        t=e.terrain
        _,problem=t.straight(s,yaw,1.85,{}) if t else ([],None)
        e.step_note.update(rock_line=problem,rock_bearing=round(yaw,2))
        active=e.guard.exits.mode=='rock' and e.guard.exits.rock_start==t.start if t else False
        if t and (problem or active or e.blocked or recovery):
            self.stride=None
            move=approach(e,s,site,recovery)
            if move:
                self.last_cut=e.step_note.get('rock_cut')
                return move
        # Pay for a turn only once: revalidate the selected dry stride
        # before facing the rock again. Never carry movement across a pause.
        if self.stride:
            heading,tick=self.stride
            self.stride=None
            if 0<now-tick<=8 and not e.blocked:
                for _,off,end in e.goal_strides(s,site):
                    if off or abs(wrap(heading-s['yaw']))>=9:continue
                    if e.guard.risk((end[0],end[2]),now):continue
                    e.step_note['rock_stride']=end
                    return e.note('返回石壁','复核转向后的干地，再迈步靠近矿面',
                                  'forward_jump' if end[1]>s['y']+.4 else 'forward')
        if abs(angle)>75 and turn and dy<=1.5 and not recovery:
            return e.note('返回石壁','转向先前观察到的石壁，避开原水下站位',turn)
        here=(s['x'],s['y'],s['z'])
        if dist<4.5 and dy<=1.5 and (not self.inspected or math.dist(here,self.inspected)>.7):
            if turn:return e.note('复查石壁','在干岸面向记住的岩面',turn)
            pitch=math.degrees(math.atan2(s['y']+.62-y,max(.5,dist)))
            look=e._pitch_towards(s,max(-45,min(45,pitch)),8)
            if look:return e.note('复查石壁','按记忆高度重新查看是否存在可挖入口',look)
            # A nearby single block can reveal another face, but never
            # swing at coordinates without a current camera observation.
            self.inspected=here
            if dist<2.3:
                self.discard(e,site,'近处没有可用的连片入口')
                return
        elif abs(s['pitch'])>20 and (dist>=4.5 or dy>1.5):
            return e.note('返回石壁','回正视野，检查干地路线','look_level')
        # Clear leaves/dirt above a step at the approach, with the
        # normal headroom, liquid, support and crosshair checks.
        if e.cut_goal:
            move=e.continue_cut(s)
            if move:return move
        strides=[a for a in e.goal_strides(s,site) if not e.guard.risk((a[2][0],a[2][2]),now)
                 and not (e.blocked and abs(a[1])<15)]
        if t and not (problem or active or e.blocked or recovery) and not any(
                math.dist(end,site)<range3-.15 for _,_,end in strides):
            move=approach(e,s,site,recovery)
            if move:
                self.last_cut=e.step_note.get('rock_cut')
                return move
        if not strides:
            t=e.terrain
            if t and not e.hazard(s,180) and not e._wet_ahead(s,180):
                path,bad=t.straight(s,s['yaw']+180,2.1,{})
                if (path and not bad and e.mem.last_macro!='back'
                        and all(q[1]==t.start[1] and t.stand(*q) for q in path)):
                    return e.note('绕行石壁','前方没有可靠落点，沿安全平地退一步','back')
            return e.note('绕行石壁','复查侧面通路，停滞时改走出口','turn_right_big')
        if dy>1.5:
            # Nearby in X/Z may still mean seven blocks above the target.
            # Prefer a safe step down over oscillating toward a buried point.
            _,off,end=min(strides,key=lambda a:(math.dist(a[2],site)+abs(a[2][1]-y)+.05*a[0],abs(a[1])))
        else:
            _,off,end=min(strides,key=lambda a:(abs(wrap(a[1]-angle))>=10,a[0]))
        if off:self.stride=(s['yaw']+off,now)
        adjust=e._turn_towards(s,s['yaw']+off)
        return e.note('返回石壁','从干地靠近原石壁，见到合适石面再开挖',
                      adjust or ('forward_jump' if end[1]>s['y']+.4 else 'forward'))
