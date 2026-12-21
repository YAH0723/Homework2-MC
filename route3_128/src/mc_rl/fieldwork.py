"""Teacher only: inspect local footing and prioritize already exposed resources."""
import math
from mc_rl.region_memory import RegionMemory, zone
from mc_rl.dry_travel import project,xy
from mc_rl.terrain import DIRECTIONS
from mc_rl.outcrop import Outcrops
from mc_rl.coal_access import CoalAccess
from mc_rl.woodcraft import wrap

# Sand and gravel share code 9 in the teacher grid. Neither is a roof.
SHAFT_FLOOR=(4,5,6,9)
SHAFT_WALL=(2,4,5,6,9)

def roof_stock(s):
    return s['dirt']>=1 or s['cobblestone']>=1

def shaft_layers(t,cell):
    x,y,z=cell
    return [[t.block(x+i,y-depth,z+j) for i,j in ((0,0),)+DIRECTIONS]
            for depth in (1,2,3)]

def shaft_site(t,cell,has_pick,has_roof=False):
    """Require continuous support through all three observable layers."""
    x,y,z=cell
    if not t.stand(x,y,z):return '落脚点无支撑或净空不足'
    if any(t.block(x+i,y+h,z+j) in (7,8,12) for i,j in DIRECTIONS for h in (0,1)):
        return '相邻液体或仙人掌'
    for depth,layer in enumerate(shaft_layers(t,cell),1):
        material=layer[0]
        if material not in SHAFT_FLOOR:return '下方有空洞、液体或未知方块'
        if material in (5,6) and not has_pick and depth<=2:return '前两层需要镐'
        if any(w not in SHAFT_WALL for w in layer[1:]):return '井壁缺支撑、临水或未知'
        if 9 in layer and not has_roof:return '沙砾地开挖前需备好泥土或圆石'
    return ''


def site_release(e,s):
    """Open a safe uphill step or cross a short gap to a confirmed dry bank."""
    from mc_rl.rock_path import opening,clear_path
    from mc_rl.woodcraft import target_angles
    t=e.terrain
    x,y,z=t.start
    if (not t.stand(*t.start) or abs(s['y']-y)>.12 or e.swimming or e.landing):
        return
    options=[]
    now=e.mem.ticks
    f=e.field
    if f.site_step:
        goal,expiry=f.site_step
        a,h,b=goal
        if now>=expiry or h!=y+1 or abs(a-x)+abs(b-z)!=1 or e.blocked>=2:
            f.site_step=None
        elif t.stand(*goal) and t.block(x,y+2,z)==1:
            yaw,_,_=target_angles(a+.5-s['x'],0,b+.5-s['z'])
            turn=e._turn_towards(s,yaw)
            if turn:return e.note('选址开路','转向已经清开的台阶',turn)
            cells,bad=t.straight(s,s['yaw'],1.4,{})
            f.site_step=None
            if (cells and cells[0]==goal and not bad and not e._wet_ahead(s)
                    and not e._exit_risk(s,0,False) and not e.guard.risk((a+.5,b+.5),now)
                    and not e.lava.recent((a+.5,b+.5),now)):
                return e.note('选址开路','落脚和净空已复核，从台阶跳出','forward_jump')
    for dx,dz in DIRECTIONS:
        a,b=x+dx,z+dz
        if e.lava.recent((a+.5,b+.5),now) or e.guard.risk((a+.5,b+.5),now):continue
        gate=opening(e,s,t.start,a,b)
        if not gate or gate[0][1]<=y or (t.start,gate[0]) in e.guard.exits.fail:continue
        # No unsupported sand at the landing, and no cutting overhead.
        if gate[1][0][::2]==(x,z) or t.block(a,y-1,b) not in SHAFT_WALL:continue
        locked=f.site_step and f.site_step[0]==gate[0]
        options.append((not locked,gate[2],gate[1][0],gate[0]))
    if options:
        _,_,cell,goal=min(options)
        move=clear_path(e,s,cell)
        if move:
            if not f.site_step or f.site_step[0]!=goal:f.site_step=(goal,now+224)
            e.step_note['site_open']=cell
            return e.note('选址开路','复核台阶上方障碍，保留下层落脚格',move)
    # Only commit to water when both the landing and the full stride are safe.
    choices=[]
    for d in range(-165,181,15):
        ray=e._escape_ray(s,d)
        if not ray or ray[1] is None or ray[1]>4 or e._exit_risk(s,d,True):continue
        target=project(s,d,ray[1])
        a,b=map(math.floor,target)
        if not any(t.stand(a,h,b) for h in (y,y+1,y-1)):continue
        if e.lava.recent(target,now) or e.guard.risk(target,now):continue
        if any(math.dist(target,q)<2 for q,until in e.field.failed_zones if until>now):continue
        choices.append((abs(d)/90+ray[1],d,target))
    if choices:
        _,d,target=min(choices)
        e.step_note['site_bank']=target
        if d:return e.note('选址脱困','干地反复折返，转向已核实的近岸',e._turn_towards(s,s['yaw']+d))
        e.cross_goal=e.shore_goal=target
        return e.note('主动涉水','已复核短水道、对岸支撑和跳跃落点','forward_jump')


def site_search(e,s,why,*,prefer_three=False):
    e.ground_search+=1
    e.step_note['site_reject']=why
    t=e.terrain
    f=e.field
    now=e.mem.ticks
    pick=bool(s['wooden_pickaxe'])
    # We only arrive here after rejecting this shaft. Finish an
    # interrupted headroom cut before choosing a competing direction.
    if e.cut_goal and not e.landing:
        move=e.continue_cut(s)
        if move:return move
    # Failed translations are evidence. Turning and braking are not.
    f.site_blocked={q:end for q,end in f.site_blocked.items() if end>now}
    if f.site_attempt:
        start,goal,at=f.site_attempt
        if (now-at<=24 and e.mem.last_macro in ('forward','forward_jump','back')
                and math.dist(xy(s),start)<.15):
            f.site_blocked[goal]=now+96
            e.step_note['site_blocked']=goal
        f.site_attempt=None
    # Check a valid site first (in cover), then let escape own the next
    # decisions. A walkable transit cell does not cancel the escape.
    f.rejections+=1
    if f.evac_origin is not None and (now>=f.evac_until or math.dist(xy(s),f.evac_origin)>=7):
        f.evac_origin=None
        f.rejections=0
    if f.evac_origin is None and (e.loop_event or f.rejections>=9):
        f.failed_zones=[(q,end) for q,end in f.failed_zones if end>now][-4:]
        f.failed_zones.append((xy(s),now+720))
        f.evac_origin=xy(s)
        f.evac_until=now+240
        f.site_heading=None
        e.guard.exits.clear()
        e.queue.clear()
        e.step_note['site_escape_begin']=e.loop_event or '连续未找到可挖井位'
        if any(math.dist(xy(s),q)<6 for q,_ in f.failed_zones[:-1]):
            f.site_release_until=now+128
    if f.evac_origin is not None:
        e.step_note['site_escape_from']=f.evac_origin
        e.exit_origin=f.evac_origin
        e.exit_until=f.evac_until
        planner=e.guard.exits
        # A second failed sweep needs a different exit, not another visit to
        # the same dry tile. A real shaft candidate still wins in cover().
        if f.site_step or now<max(planner.recover_until,f.site_release_until):
            move=site_release(e,s)
            if move:return move
        move=planner.step(e,s,'site')
        if move:return move
        # No local path: use the existing branch memory and exit fallback.
        move=e.leave_loop(s)
        if move:return move
    # Keep an absolute bearing across 15/60-degree turns. Recheck the entire
    # stride each time. Allow dry transit even if this stride ends on a poor shaft site.
    choices=[]
    for d in range(-165,181,15):
        if e.hazard(s,d) or e._wet_ahead(s,d):continue
        cells,bad=t.straight(s,s['yaw']+d,1.85,{})
        if bad or not cells or any(not t.stand(*q) for q in cells):continue
        goal=cells[-1]
        if goal in f.site_blocked or goal in f.failed_digs or (t.start,cells[0]) in e.guard.exits.fail:continue
        jump=any(y>t.origin[1] for _,y,_ in cells)
        if jump:
            beyond,bad=t.straight(s,s['yaw']+d,2.55,{})
            if bad or any(not t.stand(*q) for q in beyond):continue
        transit=bool(shaft_site(t,goal,pick,roof_stock(s)))
        if prefer_three and not pick and t.block(goal[0],goal[1]-3,goal[2]) in (5,6):
            transit=True
        loose=not transit and any(9 in layer for layer in shaft_layers(t,goal))
        locked=bool(f.site_heading and now<f.site_heading[1]
                    and abs(wrap(s['yaw']+d-f.site_heading[0]))<8)
        # A clear, level reverse stride needs no 180-degree turn.
        reverse=d==180 and all(y==t.origin[1] for _,y,_ in cells)
        value=(1.6 if reverse else abs(d)/45)+e.trail_cost(s,d)+t.bank_cost(goal)
        choices.append((transit,not locked,loose,value,d,goal,jump,reverse))
    if choices:
        transit,fresh,_,_,d,q,jump,reverse=min(choices)
        e.lane=s['yaw']+d
        if fresh:f.site_heading=e.lane,now+64
        e.step_note.update(site_candidate=q,site_heading=e.lane,site_transit=transit)
        turn=e._turn_towards(s,e.lane)
        if turn and not reverse:return e.note('庇护选址',why+'，转向已检查的干地',turn)
        f.site_heading=None
        f.site_attempt=xy(s),q,now
        if reverse:return e.note('庇护换位','退往已确认平坦的干地，站稳后复核','back')
        return e.note('庇护换位','先通过干地，站稳再检查坑位' if transit else '走向合适地面，落脚后复核',
                      'forward_jump' if jump else 'forward')
    f.site_heading=None
    if e.exit_origin is not None:
        move=e.leave_loop(s)
        if move:return move
    return e.explore_route(s,{},'寻找安全地面')


class Field:
    def __init__(self):
        self.regions=RegionMemory()
        self.visited=self.regions.visited
        self.last_rock=None
        self.last_progress=0
        self.started=None
        self.next_scan=0
        self.heading=None
        self.hold=0
        self.seen=set()
        self.fail={}
        self.access=CoalAccess()
        self.site_heading=None
        self.site_attempt=None
        self.site_blocked={}
        self.failed_digs={}
        self.rejections=0
        self.evac_origin=None
        self.evac_until=0
        self.site_release_until=0
        self.site_step=None
        self.failed_zones=[]
        self.committed=False
        self.reason=''
        self.places={}
        self.last_drop=None
        self.defer_lighting=None
        # World block -> (last seen tick, viewpoint). Never inspect buried blocks.
        self.seams={}
        self.outcrops=Outcrops()
        self.returning=None
        self.approach_best=math.inf
        self.return_progress=0
        self.return_area=None
        self.return_anchor=None
        self.return_since=0
        self.recall_tick=-1000
        self.near_view=False
        self.last_check=-1000
        self.recheck_since=None

    def remember(self,e,s,visible):
        now=e.mem.ticks
        self.fail={q:until for q,until in self.fail.items() if until>now}
        if s['coal'] or s['torch'] or self.committed:
            if self.seams:e.step_note['ore_cleared']='supplied' if s['coal'] or s['torch'] else 'shelter'
            self.seams.clear()
            self.returning=None
            return
        for q,(tick,_) in list(self.seams.items()):
            if now-tick>3600 or (q in visible and visible[q]!=6):
                del self.seams[q]
                e.step_note['ore_expired']=q
        found=[]
        for q,v in self.places.items():
            if v!=6 or q in self.fail:continue
            if q not in self.seams:found.append(q)
            if q==self.returning:
                e.step_note['ore_reacquired']=q
                self.returning=None
            self.seams[q]=now,(s['x'],s['y'],s['z'])
        if found:e.step_note['ore_saved']=found
        if self.returning not in self.seams:self.returning=None
        if self.seams:e.step_note['ore_memory']=len(self.seams)

    def safe_seam(self,e,q):
        now=e.mem.ticks
        if q not in self.seams or q in self.fail:return False
        _,(x,y,z)=self.seams[q]
        return not (e.guard.visible or now<e.guard.escape_until
                    or e.guard.risk((q[0]+.5,q[2]+.5),now)
                    or e.guard.risk((x,z),now))

    def recall(self,e,s,p):
        if (not self.seams or e.wall or e.swimming or e.landing or self.committed
                or not s['wooden_pickaxe'] or s['life']<=10):return
        now=e.mem.ticks
        safe=[q for q in self.seams if self.safe_seam(e,q)]
        if not safe:
            e.step_note['ore_paused']='danger'
            self.returning=None
            return
        def distance(q):
            return math.dist((s['x'],s['y'],s['z']),self.seams[q][1])
        q=self.returning if self.returning in safe else min(safe,key=lambda q:(distance(q),q))
        # We see neither a drop nor an ore here. A real, reachable
        # probe takes precedence over a remembered viewpoint, including
        # the recheck after equipping the pick. Do not consume a stale ray.
        probe=e._try_stone(s,p,ray_only=True)
        if probe:
            e.step_note['probe_before_recall']=q
            return probe
        # Several adjacent ore blocks can share an unreachable viewpoint.
        # Switching block IDs must not reset progress in the same pocket.
        if (self.return_area is None or math.dist(q,self.return_area)>3 or
                math.dist(xy(s),self.return_anchor)>2 or now-self.recall_tick>32):
            self.return_area,self.return_anchor,self.return_since=q,xy(s),now
        self.recall_tick=now
        d=distance(q)
        # One step can drift a few tenths while braking. Use hysteresis and
        # count only time actually looking back at the remembered face.
        same_view=q==self.returning and self.near_view
        self.near_view=d<(2.1 if same_view else 1.7)
        if self.near_view:self.return_since=now
        if now-self.return_since>=64:
            nearby=[k for k in self.seams if math.dist(q,k)<=3]
            for k in nearby:
                self.seams.pop(k)
            self.returning=self.return_area=None
            e.step_note['ore_reroute']=nearby
            e.exit_origin=xy(s)
            e.exit_until=now+80
            e.exit_heading=e.exit_goal=None
            e.guard.exits.clear()
            return e.leave_loop(s) or e._break_isolation(s)
        if q!=self.returning:
            self.returning=q
            self.approach_best=math.inf
            self.recheck_since=None
        if d<self.approach_best-.45:
            self.approach_best,self.return_progress=d,now
        e.step_note.update(ore_return=q,ore_view=self.seams[q][1],ore_distance=round(d,2))
        op=None
        if self.near_view:
            dx,dz=q[0]+.5-s['x'],q[2]+.5-s['z']
            aim=math.degrees(math.atan2(s['y']+1.62-q[1]-.5,math.hypot(dx,dz)))
            op=e._turn_towards(s,math.degrees(math.atan2(-dx,dz))) or e._pitch_towards(s,aim,8)
        if not self.near_view or op or now-self.last_check>24:
            self.recheck_since=None
        self.last_check=now
        if self.near_view and not op:
            if self.recheck_since is None:self.recheck_since=now
            e.step_note['ore_aligned_ticks']=now-self.recheck_since
        if (now-self.return_progress>=200 or
                (self.recheck_since is not None and now-self.recheck_since>=64)):
            self.seams.pop(q,None)
            self.fail[q]=now+320
            self.returning=None
            e.step_note['ore_abandoned']=q
            return
        if self.near_view:
            return e.note('复核矿面','回到观察位置，重新确认矿面，不对记忆位置盲挖',op or 'sneak')
        x,y,z=self.seams[q][1]
        target_yaw=math.degrees(math.atan2(s['x']-x,z-s['z']))
        angle=wrap(target_yaw-s['yaw'])
        turn=e._turn_towards(s,target_yaw)
        if abs(angle)>90 and turn:return e.note('返回煤矿','危险已解除，转向此前看见煤矿的位置',turn)
        choices=[c for c in e.goal_strides(s,(x,y,z))
                 if not e.guard.risk((c[2][0],c[2][2]),now) and not (e.blocked and abs(c[1])<15)]
        if not choices:return e.detour(s,'返回矿面时前路受阻')
        # Returning deliberately revisits recent footprints. Do not let
        # exploration cost deflect a clear, already aligned stride.
        _,off,end=min(choices,key=lambda c:(abs(wrap(c[1]-angle))>=9,c[0]))
        turn=e._turn_towards(s,s['yaw']+off)
        return e.note('返回煤矿','沿可通行地形返回观察位置，重新寻找煤面',
                      turn or ('forward_jump' if end[1]>s['y']+.4 else 'forward'))

    def observe(self,e,s,p):
        now=e.mem.ticks
        visible=dict(e.sight.around)
        visible.update(p.get('observed',{}))
        self.places={q:v for q,v in visible.items() if v in (5,6)}
        self.access.feedback(e,s)
        self.remember(e,s,visible)
        if e.task.name in ('survive_day','nightfall','torch'):
            self.outcrops.observe(e,s,self.places)
        for q,v in self.places.items():
            key=(q[0]//4,q[1]//4,q[2]//4,v)
            if key not in self.seen:
                self.seen.add(key)
                self.last_rock=now
                self.last_progress=now
        if e.at_start and any(s[k]>e.at_start[k] for k in ('coal','cobblestone')):
            self.last_progress=now
        if self.started is None and s['wooden_pickaxe']:
            self.started=now
            self.last_progress=now
        e.step_note.update(rock_cells=len(self.places),ore_cells=sum(v==6 for v in self.places.values()),
                           visited_sectors=len(self.visited))

    def budget(self,e,s,deadline):
        now=e.mem.ticks
        if not e.terrain:return deadline
        # Budget depends on remaining daylight, landing, current supplies and actual progress.
        t=e.terrain
        unsuitable=shaft_site(t,t.origin,bool(s['wooden_pickaxe']),roof_stock(s))
        dry_miss=self.started is not None and now-self.last_progress>=2200
        risk=e.guard.active_zones(now) or s['life']<16
        reserve=0
        # Base cutoff leaves 600 ticks until 12600. Allow extra travel
        # on a poor site, but keep daylight even if supplies are ready.
        if unsuitable or e.landing:reserve+=300
        if risk:reserve+=800
        # Reserve time to leave the drift. Supplies alone never end daylight.
        if e.wall and e.wall.start:reserve+=min(600,80+24*int(e.wall.depth))
        cutoff=max(6200,deadline-reserve)
        e.step_note.update(shelter_base=deadline,shelter_reserve=reserve,shelter_trigger=cutoff,site_risk=unsuitable,
            stale_search=bool(dry_miss),risk=bool(risk),remaining=12600-now)
        return cutoff

    def settle(self,e,s,p,t,deadline):
        now=e.mem.ticks
        cutoff=self.budget(e,s,deadline)
        if not self.committed and (now>=cutoff or s['life']<=10 or e.shaft_anchor):
            self.committed=True
            self.reason='低生命值' if s['life']<=10 else '昼夜预算与选址风险'
            e.step_note['switch_to_shelter']=self.reason
            e.queue.clear()
            e.escape_yaw=None
        if not self.committed:return
        e.teacher.plan='主动庇护 · '+self.reason
        if e.wall and not e.shaft_anchor:
            if e.wall.start and e.wall.along(s)>e.wall.entry_offset+.3:
                return e._retreat(s,'到达选址时间，先退出水平矿道')
            e.wall=None
        # A failed site can clear the shaft anchor. Do not retry the same
        # failed recipe at every replacement site. The sealed shaft has its
        # own lighting controller and another chance after cover is confirmed.
        stock=(s['coal'],s['stick'],s['torch'])
        if e.feedback.blocked('craft_torch'):
            self.defer_lighting=stock
        elif self.defer_lighting!=stock:
            self.defer_lighting=None
        if (s['coal'] and s['stick'] and not s['torch'] and not e.shaft_anchor
                and s['life']>10 and self.defer_lighting is None):
            return e.note('准备照明','保留火把供封顶后照明','craft_torch')
        return e.teacher.protect(s,p,t)

    def pickup_coal(self,e,s,p):
        now=e.mem.ticks
        # An item observed in the real field of view outranks another seam.
        items=[m for m in p.get('entities',()) if m['name']=='coal' and abs(m['dy'])<2]
        if items and not s['coal']:
            item=min(items,key=lambda m:math.hypot(m['dx'],m['dz']))
            ident=item.get('id')
            if self.last_drop is None or self.last_drop[0]!=ident:self.last_drop=(ident,now)
            if now-self.last_drop[1]<104:
                yaw=math.degrees(math.atan2(-item['dx'],item['dz']))
                turn=e._turn_towards(s,yaw)
                if turn:return e.note('拾取煤','转向看见的煤掉落物',turn)
                if not e.hazard(s) and not e._wet_ahead(s):
                    return e.walk(s,p,'拾取煤','先确认煤入包，再寻找下一处')

    def closest_ore(self,e,s,p):
        pickup=self.pickup_coal(e,s,p)
        if pickup:return pickup
        now=e.mem.ticks
        self.fail={k:v for k,v in self.fail.items() if v>now}
        ores=[q for q,v in self.places.items() if v==6 and self.safe_seam(e,q)]
        locked=self.access.lock
        # A camera turn can hide a seam during a side step. Keep the movement
        # owner until the step is executed or progress times out, even in a drift.
        attempt=self.access.targets.get(locked)
        committed=attempt is not None and (attempt.heading is not None or e.wall is not None)
        if locked in self.seams and self.safe_seam(e,locked) and math.dist(
                (s['x'],s['y']+1.62,s['z']),tuple(i+.5 for i in locked))<=(10.5 if committed else 5.5):
            q=locked
            if committed and q not in ores:e.step_note['ore_hold']=q
        elif ores:
            q=min(ores,key=lambda c:math.dist((s['x'],s['y']+1.62,s['z']),tuple(i+.5 for i in c)))
        else:
            return self.recall(e,s,p)
        self.returning=None
        recovery=self.access.reposition(e,s,q)
        if recovery:return recovery
        if q in ores:e.step_note['exposed_ore']=q
        else:e.step_note['coal_occluded']=q
        return self.access.aim(e,s,p,q)

    def frontier(self,e,s,p):
        if not e.terrain or e.swimming:return
        drift=self.regions.steer(e,s,p,'搜索煤矿')
        if drift:
            self.next_scan=self.hold=0
            return drift
        now=e.mem.ticks
        if now>=self.next_scan or e.blocked:
            options=[]
            t=e.terrain
            for d in (0,15,-15,30,-30,45,-45,60,-60,90,-90,120,-120,180):
                if e._wet_ahead(s,d) or e.hazard(s,d):continue
                cells,bad=t.straight(s,s['yaw']+d,3.6,{})
                if bad or not cells or any(not t.stand(*c) for c in cells):continue
                x,z=project(s,d,8.)
                visits=self.visited[zone((x,z))]
                rock=sum(1 for i,y,j in self.places if math.hypot(i+.5-x,j+.5-z)<5
                         and y>=t.start[1]-1 and all(math.hypot(i+.5-a,j+.5-b)>=6 for a,_,b in e.retired))
                score=2*min(2,cells[-1][1]-t.start[1])+min(7,rock)-4*min(3,visits)
                score-=abs(d)/32+t.bank_cost(cells[-1])+e.trail_cost(s,d)
                if t.block(cells[-1][0],cells[-1][1]-1,cells[-1][2])==9:score-=2
                if e.blocked and abs(d)<25:score-=12
                options.append((score,d,rock))
            self.next_scan=now+112
            if options:
                _,d,n=max(options)
                self.heading=e.lane=s['yaw']+d
                self.hold=now+72
                e.travel=0
                e.step_note.update(frontier_yaw=self.heading,frontier_rocks=n)
        if self.heading is not None and now<self.hold and not e.blocked:
            turn=e._turn_towards(s,self.heading)
            if turn:return e.note('搜索煤矿','转向少走过、有裸石或视野较高的通道',turn)
        return e.explore_route(s,p,'搜索煤矿')
