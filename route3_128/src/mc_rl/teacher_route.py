"""Teacher-only behaviour. Reuse the v20 sight filter and the original 33-action API."""
import math
from collections import deque

from mc_rl.teachers import TEACHERS
from mc_rl.teachers.base import ExtensionTeacher
from mc_rl.combat_defense import Defense
from mc_rl.woodcraft import WoodSkills, face_cell
from mc_rl.approach import Approach
from mc_rl.terrain import Terrain
from mc_rl.contact import veto
from mc_rl.canopy import Descent
from mc_rl.day_safety import roof_action, roof_face, LavaRetreat, ShaftLight, airborne, safe_motion, rim_departure
from mc_rl.fieldwork import Field, shaft_site, site_search, shaft_layers, roof_stock, SHAFT_FLOOR
from mc_rl.site_choice import Workbench, landing_check
from mc_rl.mining import Mining
from mc_rl.hunt_lock import HuntLock
from mc_rl.meal_run import MealRun
from mc_rl.navigation import Navigation
from mc_rl.privileged import BLOCK_CODES, GRID_MIN, GRID_MAX, grid_index
from mc_rl.teacher_sight import TeacherSight
from mc_rl.teacher_feedback import ActionFeedback
from mc_rl.macros import MACRO_INDEX, action_mask


def heading(x, z):
    return math.degrees(math.atan2(-x, z))


def angle(d):
    return (d + 180) % 360 - 180


def world(s, p):
    return tuple(s[k]+v for k,v in zip('xyz',p))


def relative(s, p):
    return tuple(v-s[k] for k,v in zip('xyz',p))


def distance(a,b):
    return math.hypot(a[0]-b[0],a[2]-b[2])


class PilotRoute(WoodSkills, Mining, HuntLock, Navigation, MealRun):
    """A decision is a request. Check the following observation for its effect."""
    def reset_route(self):
        # New instance for every episode, even on consecutive identical tasks.
        controller = TEACHERS.get(self.task.name)
        self.teacher = controller(self) if controller else ExtensionTeacher(self)
        self.guard=Defense()
        self.field=Field()
        self.feedback=ActionFeedback()
        self.lamp=ShaftLight()
        self.roof_misses=set()
        self.roof_turns=0
        self.roof_lowered=False
        self.lava=LavaRetreat()
        self.descent=Descent()
        self.rim_heading=None
        self.sight=TeacherSight()
        self.prev=self.at_start=None
        self.bench=Workbench()
        self.stopping=0
        self.blocked=self.still=self.looks=self.travel=self.water_tries=0
        self.station_timer=0
        self.queue=deque()
        self.reset_hunt()
        self.reset_navigation()
        self.reset_meal()
        self.reset_wood()
        self.approach = Approach()
        self.chip=0
        self.terrain=None
        self.placed_fail=0
        self.new_table=False
        self.at_table=0
        self.sealed_fail=self.dig_failed=0
        self.reset_mine()
        self.lane=None
        self.scan_index=0
        self.route_phase=self.route_reason=''
        self.last_intent=None

    def note(self, phase, reason, macro):
        self.route_phase=phase
        self.route_reason=reason
        self.last_intent=macro
        return macro

    def observe_result(self,s,mem):
        if self.prev is None:
            return
        a=self.prev
        # DAgger can execute a student action instead of our previous proposal.
        m=mem.last_macro
        self.feedback.observe(a,s,mem,self.step_note)
        moved=math.hypot(s['x']-a['x'],s['z']-a['z'])
        self.still=self.still+1 if moved<.15 else 0
        self.looks=self.looks+1 if m.startswith(('turn_','look_')) else 0
        if m in ('forward','forward_jump','sprint_jump','back'):
            self.blocked=self.blocked+1 if moved<.15 else 0
            if moved>=.15:
                self.travel+=1
        # A blocked jump only tells us about the corridor we just tried.
        # After an actual turn, let the new heading be tested independently.
        if m.startswith('turn_') and abs(angle(s['yaw']-a['yaw']))>=9:
            self.blocked=0
        if m != self.last_intent:
            self.queue.clear()
            if self.shaft_anchor and not self.committed and self.last_intent=='dig_down' and m!='dig_down':
                self.shaft_anchor=None
        if m in ('craft_pickaxe','craft_sword'):
            item='wooden_'+m[6:]
            self.at_table = self.at_table+1 if s[item]<=a[item] else 0
            if self.at_table>=4:
                self.new_table=True
                self.at_table=0
        if m=='place_table':
            self.placed_fail=self.placed_fail+1 if s['crafting_table']>=a['crafting_table'] else 0
            self.bench.result(a,not self.placed_fail,mem.ticks)
            if not self.placed_fail:
                self.new_table=False
                self.at_table=0
        if m=='dig_down':
            self.dig_failed=self.dig_failed+1 if a['y']-s['y']<.25 else 0
            if a['y']-s['y']>=.75:
                self.roof_misses.clear()
                self.roof_turns=0
        if m=='seal_above':
            if s['sealed']<=a['sealed']:
                side,_=roof_face(a)
                self.roof_misses.add(side)
                self.step_note['roof_miss']=side
            else:
                self.roof_misses.clear()
                self.roof_turns=0
            self.sealed_fail=self.sealed_fail+1 if s['sealed']<=a['sealed'] else 0
        if s['sealed'] or self.task.name=='torch':
            self.lamp.observe(self,s)
        if s['log']>a['log']:
            self.release_tree()
            self.pickup=None
            self.pickup_until=0
            # Entity telemetry can still contain the item just collected.
            self.pickup_cooldown=max(self.pickup_cooldown,mem.ticks+8)
            self.chip=0
            self.looks=0
        if s['meat']>a['meat']:
            self.meat_collected(s,a,mem)
        if m=='chop' and s['log']<=a['log']:
            self.chip+=1
        if moved>=.5:
            self.chip=0

    def cell(self,s,x,y,z):
        if self.grid is None:
            return None
        i,j,k=(math.floor(v)-math.floor(s[key]) for key,v in zip('xyz',(x,y,z)))
        if not all(a<=v<=b for a,v,b in zip(GRID_MIN,(i,j,k),GRID_MAX)):
            return None
        return int(self.grid[grid_index(i,j,k)])

    def column(self,s,off=0,length=1.25):
        r=math.radians(s['yaw']+off)
        x,z=s['x']-math.sin(r)*length,s['z']+math.cos(r)*length
        return [self.cell(s,x,s['y']+h,z) for h in (-3,-2,-1,0,1,2)]

    def hazard(self,s,off=0,length=1.25):
        q=self.column(s,off,length)
        return any(c in (7,8) for c in q[2:5]) or q[:4]==[1]*4

    def walk(self,s,p,phase,why,run=False):
        q=self.column(s)
        ray=p.get('ray') or {}
        if self.hazard(s) or (self.grid is not None and self._wet_ahead(s,reach=5.1 if run else 2.4)):
            return self.detour(s,'前方有水、岩浆或落差')
        if self.grid is not None:
            if q[4]!=1 or (q[3]!=1 and q[5]!=1) or self.blocked:
                dig=self.try_step_cut(s)
                if dig:return dig
            # V20 one-stride geometry checks. Use the short sweep to climb a lip.
            if self.terrain is not None and not self.blocked:
                cells,issue=self.terrain.straight(s,s['yaw'],1.85,{})
                if issue=='behind_step' and cells and cells[0][1]>self.terrain.start[1]:
                    cells,issue=self.terrain.straight(s,s['yaw'],1.35,{})
                if issue in ('drop','liquid'):
                    return self.detour(s,'复核整步落点，避开水域或陡降')
                if issue=='corner' and not cells and q[4]==1:
                    return self.detour(s,'斜向通道被墙角遮挡，换方向再走')
                if issue in ('wall','corner'):
                    dig=self.try_step_cut(s)
                    if dig:return dig
                if not issue and any(c[1]>self.terrain.start[1] for c in cells):
                    return self.note(phase,'检查起跳和落脚净空后跳上一格','forward_jump')
            if q[3]!=1 and q[4]==q[5]==1 and self.blocked<2:
                return self.note(phase,'前方一格台阶，向前跳','forward_jump')
            if q[4]!=1 or self.blocked>=2:
                if ray.get('type')=='leaves' and ray['distance']<1.4 and abs(s['pitch'])<25 and self.chip<3:
                    return self.note('清障','近处遮挡前进通道，尝试清开','chop')
                return self.detour(s,'通道受阻或前跳未能移动')
        if self.blocked:
            if self.blocked==1:
                return self.note('越障','上次位移不足 0.15 格，试跳一次','forward_jump')
            return self.detour(s,'试跳后仍未前进')
        if run and self._edge(s):run=False
        if run and self.grid is not None and any(self.hazard(s,length=r) or self.column(s,length=r)[4]!=1 for r in (2.2,3.5,4.9)):
            run=False
        if abs(s['pitch'])>27:
            return self.note(phase,'恢复行走视角','look_level')
        return self.note(phase,why,'sprint_jump' if run else 'forward')

    def explore_route(self,s,p,phase='探索',run=False):
        if phase in ('探索','探索地形','巡查地形','找树','寻找动物','结束追踪'):
            drift=self.field.regions.steer(self,s,p,phase)
            if drift:return drift
        if self.lane is None:
            self.lane=s['yaw']
        # The distance task rewards displacement, so do not turn on a timer.
        # While looking for resources, sweep about the current open corridor.
        # The four offsets sum to zero, including after a real obstacle detour.
        if self.travel>=14:
            if self.task.name!='explore':
                self.lane+=(15,-15,-15,15)[self.scan_index]
                self.scan_index=(self.scan_index+1)%4
            self.travel=0
        if self.blocked==0:
            turn=self._turn_towards(s,self.lane)
            if turn and self.looks<2:
                return self.note(phase,'保持搜索方向，分段观察侧前方',turn)
        return self.walk(s,p,phase,'沿可走地形前进，观察下一段',run)

    def workshop(self,s,p,t,kind):
        """Return None when equipped or when the day can pursue another skill."""
        tools=kind!='craft'
        sword=kind in ('tools','hunt','eat','day')
        pick=kind in ('tools','torch','day')
        if (kind=='tools' and s['wooden_sword'] and s['hand']!='wooden_sword'
                and not t.events.get('hold_sword') and not self.feedback.blocked('equip_sword')):
            return self.note('装备','木剑已入包，切换主手','equip_sword')
        need_sword=sword and not s['wooden_sword']
        target = (self.teacher.pick_target or 2) if kind == 'day' else int(pick)
        need_pick = max(0, target - int(s['wooden_pickaxe']))
        if tools and not (need_pick or need_sword):
            return None
        if not tools and t.events.get('table_placed'):
            return None
        placed=bool(t.events.get('table_placed')) and not self.new_table
        # The craft/tools lessons enforce log3 themselves. For hunt/eat,
        # two fresh logs are enough to finish the sword recipe.

        def materials(picks):
            sticks=2*picks+need_sword+int(kind in ('craft','torch','day'))
            batches=math.ceil(max(0,sticks-s['stick'])/4)
            boards=2*need_sword+3*picks+2*batches
            if not placed and not s['crafting_table']:
                boards+=4
            return boards,sticks

        boards,sticks=materials(need_pick)
        available=s['planks']+4*s['log']
        if kind in ('hunt','eat','torch') and available<boards and not placed and not s['crafting_table']:
            return self.teacher.gather(s,p)
        if kind=='day' and available<boards:
            # A second pick is optional. Only travel to an actual local target.
            move=self.teacher.gather(s,p)
            if move:return move
            basic=max(0,1-int(s['wooden_pickaxe']))
            boards,sticks=materials(basic)
            if target!=2 or available<boards:
                return None
            need_pick=basic
            self.teacher.pick_target=target=1
            self.teacher.plan='附近没有可采木材，取消备用镐，用现有材料制作工具'
            self.step_note.update(pick_target=1,spare_skipped='no_local_wood')
            if not (need_pick or need_sword):return None
        if s['planks']<boards:
            if s['log']:
                return self.note('合成','木板不足，消耗原木制作木板','craft_planks')
            return self.teacher.gather(s,p)
        if s['stick']<sticks:
            return self.note('合成','备齐工具和火把所需的木棍','craft_stick')
        if not placed:
            if not s['crafting_table']:
                return self.note('工作台','原工作台不可用，原地补一张' if self.new_table else '消耗四块木板制作工作台','craft_table')
            return self.bench.choose(self,s)
        if self.at_table in (2,3) and self.mem.last_macro in ('craft_sword','craft_pickaxe'):
            if not self.hazard(s,180):
                return self.note('调整站位','合成没有产出，后退重试','back')
            return self.note('调整站位','合成没有产出，侧转重试','turn_right')
        if s['table_near']<=.5:
            off=s.get('table_offset')
            if off and math.hypot(off[0],off[2])<6 and self.station_timer<6:
                self.station_timer+=1
                turn=self._turn_towards(s,heading(off[0],off[2]))
                if turn:
                    return self.note('工作台','转向记住的近处工作台',turn)
                return self.walk(s,p,'工作台','靠近工作台')
            self.new_table=True
            self.station_timer=0
            return self.workshop(s,p,t,kind)
        self.station_timer=0
        if need_sword:
            return self.note('工具','在工作台旁制作木剑','craft_sword')
        if need_pick:
            reason = '在工作台旁制作备用木镐' if target == 2 and need_pick == 1 else '在工作台旁制作木镐'
            return self.note('工具',reason,'craft_pickaxe')
        return None

    def light(self,s,p,t,day=False):
        if s['torch']:
            return self.lamp.place_outside(self,s)
        if s['coal']:
            if s['stick']:
                return self.note('火把','煤和木棍齐备，合成火把','craft_torch')
            if s['planks']>=2:
                return self.note('火把','补足木棍','craft_stick')
            if s['log']:
                return self.note('火把','制作木板以补木棍','craft_planks')
            return self.teacher.gather(s,p)
        return self.prospect(s,p)

    def cover(self,s,p,t):
        depth=self.shaft_depth(s)
        if depth is not None and depth>=2 and not s['sky'] and s['sealed']>=1:
            if s['meat'] and s['food']<18 and not self.feedback.blocked(self.eat(s)):
                return self.note('庇护进食','封顶后恢复饥饿值',self.eat(s))
            illumination=self.lamp.choose(self,s)
            if illumination:return illumination
            return self.note('庇护等待','已在自身竖井内，封顶且不可见天空','sneak')
        if depth is None:
            self.shaft_anchor=None
            self.committed=False
            # Probe before braking. Never anchor to a predicted landing.
            tgrid=self.terrain
            if tgrid:
                cell=tgrid.start
                reason=shaft_site(tgrid,cell,bool(s['wooden_pickaxe']),roof_stock(s))
                failed=self.field.failed_digs
                for q,until in list(failed.items()):
                    if until<=self.mem.ticks:del failed[q]
                if cell in failed:
                    reason='此格连续下挖无位移，先换位置'
                self.step_note.update(site_probe=cell,site_layers=shaft_layers(tgrid,cell),
                                      site_result=reason or '可选',roof_stock=roof_stock(s))
                if reason:
                    self.stopping=0
                    return site_search(self,s,reason)
                # The official tracker anchors the first actual dig for the
                # episode. Before digging, prefer a reachable three-layer site.
                if (self.task.name=='shelter' and not s['wooden_pickaxe']
                        and tgrid.block(cell[0],cell[1]-3,cell[2]) in (5,6)
                        and t.dig_anchor is None and self.field.rejections < 4
                        and s['life']>10 and self.mem.ticks+600 < self.task.horizon):
                    self.step_note['prefer_three']=True
                    return site_search(self,s,'第三层需镐，优先换到能手挖三层的井位',prefer_three=True)
            hold=landing_check(self,s)
            if hold:return hold
            # Stable implies origin == start. This observation, including
            # inertia after sneak, has passed the same full check again.
            self.step_note['stable_site']=tuple(s[k] for k in 'xyz')
            self.shaft_anchor=tuple(s[k] for k in 'xyz')
            self.dig_failed=self.sealed_fail=0
            self.roof_misses.clear()
            self.roof_turns=0
            self.roof_lowered=False
            depth=0
        if depth>(6.1 if self.roof_lowered else 5) or (self.dig_failed>=3 and depth<2):
            if self.terrain and self.dig_failed>=3 and depth<2:
                cell=self.terrain.start
                self.field.failed_digs[cell]=self.mem.ticks+320
                self.step_note['failed_dig_site']=cell
            self.shaft_anchor=None
            self.committed=False
            self.sealed_fail=self.dig_failed=self.ground_search=0
            return self.detour(s,'可能跌入洞穴或坑位不合适，尝试离开')
        # A full dig macro may end part way through a fall in loose sand.
        # At 1.77 blocks the two-block roof check would otherwise be skipped.
        if (depth>0 and self.terrain and abs(s['y']-round(s['y']))>.025
                and (self.mem.last_macro=='dig_down'
                     or (self.at_start and self.at_start['y']-s['y']>.05))):
            self.step_note['shaft_settle']=round(depth,3)
            return self.note('井内落稳','下挖后仍在下落，等落地复查井深和下方支撑','sneak')
        self.committed=depth>=2
        have=roof_stock(s)
        unsafe_below=(depth>=2 and self.terrain is not None and any(
            self.cell(s,s['x'],s['y']-h,s['z']) not in SHAFT_FLOOR for h in (1,2,3)))
        if depth>=2 and have and (depth>=3 or unsafe_below or self.dig_failed>=1 or s['life']<=10):
            if self.grid is not None:
                walls=sum(self.cell(s,s['x']+x,s['y']+j,s['z']+z) not in (1,7,8)
                          for j in (0,1) for x,z in ((1,0),(0,1),(-1,0),(0,-1)))
                if walls<7:
                    self.shaft_anchor=None
                    self.committed=False
                    return self.detour(s,'侧壁存在开口，不能把洞穴当作密闭竖井')
            move=roof_action(self,s,depth)
            if move:return move
            # Never reset the anchor in a deep shaft and call it a new site.
            # One further dig is permitted only after rechecking all three layers.
            tg=self.terrain
            unsafe=shaft_site(tg,tg.origin,bool(s['wooden_pickaxe']),have)
            if (not unsafe and not self.roof_lowered and depth<=3.1 and s['life']>10
                    and not self.dig_failed):
                if self._ground(p) in (5,6) and s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe':
                    return self.note('补挖准备','下方已复核，先装备木镐','equip_pickaxe')
                self.roof_lowered=True
                self.step_note['roof_deepen']=depth
                return self.note('修整竖井','原高度缺少可用井壁，确认下方三层后只补挖一次','dig_down')
            self.step_note['roof_reject']=unsafe or '已尝试可用井壁'
            if depth<3 and unsafe and self.roof_misses:
                # No top support in a shallow shaft. Retain the anchor until
                # a real step out; digging deeper could drop into a cavity.
                from mc_rl.fieldwork import site_release
                move=site_release(self,s)
                if move:return move
            return self.note('封顶受阻','无可靠落点，保留原井口，不盲目下挖','sneak')
        ground=self._ground(p)
        if s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe' and ground in (None,5,6):
            return self.note('准备庇护','脚下为石质层，装备木镐','equip_pickaxe')
        if s['hand']=='wooden_pickaxe' and ground not in (None,5,6):
            return self.note('收镐','脚下非石质层，收起木镐','equip_pickaxe')
        return self.note('挖掘庇护','从记录的井口向下挖掘','dig_down')

    def route(self,s,raw,mem,t):
        name=self.task.name
        self.hunt_event=self.shore_event=self.loop_event=''
        self.teacher.plan=''
        self.step_goal=None
        self.step_note={}
        if hasattr(t,'done'):
            self.step_note['pending_skills']=[m.key for m in self.task.milestones
                                              if not m.at_end and m.key not in t.done]
            self.step_note['end_checks']={m.key:bool(m.check(t)) for m in self.task.milestones if m.at_end}
        self.guard.note={}
        self.prev_no_gain=self.prev is not None and s['log']<=self.prev['log']
        before, prior_lock, prior_ray = self.prev, self.grove.lock, self.aim_log
        self.descent.observe(self,s,before,self.route_phase)
        self.observe_result(s,mem)
        self.confirm_strike()
        self.at_start=before
        self.prev=dict(s)
        self.grid=raw.get('grid')
        # Only normalize explicitly observed thin layers in the teacher's
        # collision grid. Holes, water and unknown support remain unchanged.
        layer=BLOCK_CODES['snow_layer']
        if self.grid is not None and layer in self.grid:
            self.grid=self.grid.copy()
            self.grid[self.grid==layer]=BLOCK_CODES['air']
            raw=dict(raw,grid=self.grid)
            self.step_note['thin_snow']=True
        # Symbolic test worlds have no terrain. Use their native target list.
        # No more sensor scans while actually inside a sealed, occupied shaft.
        depth=self.shaft_depth(s)
        if (name in ('nightfall','survive_day','shelter') and depth is not None
                and depth>=2 and s['sealed'] and not s['sky'] and s['air']>=290):
            self.sight.audit={}
            self.aim_log=None
            self.teacher.plan='已封顶，核验庇护状态'
            return self.teacher.choose(s,raw,t)
        p=self.sight.observe(s,raw,panorama=True) if self.grid is not None else raw
        if self.grid is not None and p.get('grid') is not None:
            p['grid']=p['grid'].copy()
            # Only the ground in contact and immediately adjacent walls support
            # the safety checks. They are not used as panoramic resource targets.
            for h in (-1,0,1):
                k=grid_index(0,h,0)
                p['grid'][k]=self.grid[k]
        self.route_phase=self.route_reason=''
        self.last_intent=None
        self.wood_result(s,p)
        self.terrain=Terrain(s,self.grid) if self.grid is not None else None
        cleared = False
        if (before and self.terrain and mem.last_macro == 'chop' and prior_ray
                and prior_ray.get('hit') == 'block' and 0 < prior_ray.get('distance',99) <= (7 if prior_ray.get('type') in ('stone','coal_ore') else 4)):
            cleared = self.terrain.block(*face_cell(before,prior_ray)) == 1
        self.confirm_probe(s,mem,cleared)
        self.approach.observe(s,before,prior_lock,mem.last_macro,mem.ticks,cleared)
        if cleared or self.approach.note.get('gain'):
            self.blocked=0
            self.track.steps.clear()
        self.update_navigation(s,mem,p)
        if self.terrain:
            self.field.regions.observe(s,mem.decisions)
        self.guard.watch(self,s,p,before)
        if name in ('survive_day','nightfall','torch') and self.terrain:
            self.field.outcrops.work_clock(self,s,before,prior_ray,cleared)
            self.field.observe(self,s,p)
        if self.swimming or self.landing:
            self.approach.window.clear()
            self.approach.exit=None
        # Only physical hazards pre-empt a task. Navigation alarms are advice
        # to a specific teacher, not permission to discard its target.
        if self.swimming:
            self.teacher.plan='优先换气与上岸'
            self.queue.clear()
            move=self.water_route(s,p)
        elif (brake:=self.brake_edge(s)):
            self.teacher.plan='临水或悬空，先稳住落脚点'
            move=brake
        elif airborne(self,s):
            self.teacher.plan='先落地再决定是否继续跳'
            move=self.note('落地保护','仍在空中，先松开前进键等待落稳','sneak')
        elif (defense:=self.guard.decide(self,s,p)):
            self.teacher.plan='昼夜自卫'
            self.queue.clear()
            move=defense
        elif (self.rim_heading or (self.still>=4 and self.terrain and self.terrain.rim)) and (recovery:=rim_departure(self,s)):
            self.teacher.plan='先从边缘回到有支撑的地面'
            move=recovery
        elif (descent:=self.descent.choose(self,s,p)):
            self.teacher.plan='脱离树冠后恢复原任务'
            move=descent
        elif name in ('nightfall','survive_day'):
            move=self.survival_strategy(s,p,mem,t,bool(s['food']<19 and s['meat']))
        else:
            move=self.teacher.choose(s,p,t)
        if (move in ('forward','forward_jump','sprint_jump') and not self.guard.note.get('mode')
                and not self.shaft_anchor and not self.swimming and not self.landing
                and self.route_phase not in ('寻找安全地面','拾取','拾取原木','狩猎')):
            alternative=self.guard.avoid_reentry(self,s,4.5 if move=='sprint_jump' else 1.6)
            if alternative:
                self.teacher.plan='绕开最近受袭区域'
                move=alternative
        if move=='chop':
            # Recheck the ray after switching, even during shore/loop recovery.
            material=(p.get('ray') or {}).get('type')
            if material in ('stone','coal_ore') and s['wooden_pickaxe']:
                if s['hand']!='wooden_pickaxe':
                    move=self.note('装备木镐','准星命中石头或煤矿，装备木镐后复核','equip_pickaxe')
            elif s['hand']=='wooden_pickaxe':
                move=self.note('收镐','先收镐，下一步复核清障目标','equip_pickaxe')
        # Keep the task's observations, timeouts and inventory bookkeeping alive.
        # Override the proposed action before committing it to the environment.
        # Never replace an emergency movement with a free scouting action.
        if self.feedback.blocked(move) and not self.guard.note.get('mode') and not self.swimming:
            self.step_note['deferred_action']=move
            if self.shaft_anchor or self.field.committed:
                move=self.note('庇护复核','留在井内复查状态','sneak')
            else:
                move=self.teacher.travel(s) or self.explore_route(s,p,'调整站位')
        if self.descent.holds>=2 and move=='sneak' and self.route_phase=='脱困':
            move=self.descent.replan(self,s)
        retreat=self.lava.choose(self,s,p,move)
        if retreat:
            self.teacher.plan='避开可见岩浆，确认安全后再恢复任务'
            move=retreat
        move=safe_motion(self,s,veto(self,s,move))
        if not action_mask(s)[MACRO_INDEX[move]]:
            raise ValueError('Teacher requested illegal macro '+move+' in '+name)
        return move
