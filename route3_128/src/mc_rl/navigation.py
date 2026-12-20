"""Teacher locomotion. Track actual movement, not requested macro counts."""
import math
from collections import deque
from mc_rl.dry_travel import DryTravel
from mc_rl.macros import expand
from mc_rl.day_safety import stride_risk

MOVE={'forward','forward_jump','back','sprint_jump'}
TURNS={'turn_left','turn_right','turn_left_big','turn_right_big'}
SOLID=(0,2,3,4,5,6,9)
SOFT=('leaves','dirt','grass','sand','gravel')
ANGLES=(0,15,-15,30,-30,45,-45,60,-60,75,-75,90,-90,105,-105,120,-120,135,-135,150,-150,165,-165,180)


def delta(a):
    return (a+180)%360-180


def point(s):
    return s['x'],s['z']


def bearing(a,b):
    return math.degrees(math.atan2(a[0]-b[0],b[1]-a[1]))


def project(s,offset,r):
    a=math.radians(s['yaw']+offset)
    return s['x']-r*math.sin(a),s['z']+r*math.cos(a)


class LoopWatch:
    """A short local stall or a repeated pose sequence, also on long circuits."""
    def __init__(self):
        self.steps=deque(maxlen=144)
        self.recoveries=0

    def update(self,s,m,wet):
        if m not in MOVE|TURNS:
            if m not in ('chop','equip_sword','equip_pickaxe','look_level','look_up','look_down'):self.steps.clear()
            return ''
        self.steps.append((*point(s),s['y'],s['yaw'],m,wet))
        n=len(self.steps)
        if n<7:return ''
        def close(a,b):
            return (a[4:]==b[4:] and abs(delta(a[3]-b[3]))<=8 and
                    abs(a[2]-b[2])<.65 and math.hypot(a[0]-b[0],a[1]-b[1])<.48)
        event=''
        for period in range(3,n-3):
            if all(close(self.steps[-k],self.steps[-k-period]) for k in range(1,5)):
                event=f'间隔 {period} 步重复位置、朝向与动作'
                break
        if not event and n>=12:
            recent=list(self.steps)[-12:]
            moves=sum(r[4] in MOVE for r in recent)
            if moves>=3 and max(math.dist(r[:2],point(s)) for r in recent)<2.45:
                event='连续 12 步未离开约两格范围'
        if event:
            self.steps.clear()
            self.recoveries+=1
        return event


class Navigation(DryTravel):
    def reset_navigation(self):
        self.track=LoopWatch()
        self.reset_dry()
        self.birth=None
        self.recent_land=deque(maxlen=24)
        self.shore_exclude=deque(maxlen=12)
        self.water_memory=deque(maxlen=16)
        self.swimming=False
        self.recovery_anchor=None
        self.recovery_level=self.leg_moves=0
        self.failed_bearings=deque(maxlen=5)
        self.cross_water=False
        self.cross_yaw=self.cross_goal=None
        self.landing=None
        self.escape_yaw=None
        self.escape_origin=None
        self.escape_until=0
        self.shore_goal=None
        self.shore_min=999.
        self.missed_shore=0
        self.loop_event=self.shore_event=''
        self.aim_log=None
        self.step_goal=None
        self.step_note={}
        self.dry_checks=0
        self.recovery_no=0
        self.bank_attempts=0
        self.bank_yaw=None
        self.bank_strokes=0
        self.bank_failed=deque(maxlen=3)
        self.ledge_tries={}
        self.low_roof=None
        self.ledge_target=None
        self.ledge_event=''
        self.water_event=''
        self.dive_y=None
        self.stalled_rise=0
        self.roof_turn=None
        self.braked=False

    def _water(self,s):
        here=self.cell(s,s['x'],s['y'],s['z'])
        support=self.cell(s,s['x'],s['y']-1,s['z'])
        return bool(here==7 or s['air']<300 or (self.water_tries and support in (1,7)))

    def update_navigation(self,s,mem,p):
        self.ledge_event=''
        self.aim_log=p.get('ray')
        self.shore_event=self.water_event=''
        wet=self._water(s)
        if not wet:
            self.dive_y=self.roof_turn=None
            self.stalled_rise=0
        if wet or mem.last_macro!='sneak':
            self.braked=False
        if self.birth is None:self.birth=point(s)
        self.loop_event=self.track.update(s,mem.last_macro,wet)
        if self.recovery_anchor is not None and (wet or math.dist(point(s),self.recovery_anchor)>=4):
            # Keep the crossing goal until water_route takes ownership.
            self.ledge_tries.clear()
            self.low_roof=None
            self.ledge_target=None
            self.recovery_anchor=None
            self.recovery_level=self.leg_moves=0
            self.failed_bearings.clear()
            self.cross_yaw=None
            self.escape_yaw=None
            self.track.steps.clear()
            self.loop_event=''
            self.lane=s['yaw']
        if self.loop_event:
            # Report the alarm. Task-specific recovery owns the next decision.
            self.recovery_no+=1
        if wet:
            if not self.swimming:
                self.water_tries=0
                self.bank_attempts=0
                self.shore_event='进入水域'
                self.shore_goal=self.cross_goal if mem.last_macro=='forward_jump' else None
                self.cross_goal=self.cross_yaw=None
                self.shore_min=999.
                self.missed_shore=0
                self.landing=None
                self.escape_yaw=self.lane=self.wall=None
            if self.cell(s,s['x'],s['y'],s['z'])==7:
                if not self.water_memory or math.dist(self.water_memory[-1],point(s))>=.75:
                    self.water_memory.append(point(s))
        elif self.swimming:
            self.bank_yaw=None
            self.bank_strokes=0
            self.bank_failed.clear()
            self.cross_goal=self.cross_yaw=None
            self.queue.clear()
            self.water_tries=self.travel=self.scan_index=self.dry_checks=0
            self.lane=self.wall=self.escape_yaw=self.shore_goal=None
            self.landing=point(s)
            self.shore_event='站上干地，取消原搜索朝向'
            self.escape_until=mem.decisions+24
        if not wet and self.cross_yaw is None:self.cross_goal=None
        if not wet and self.cell(s,s['x'],s['y']-1,s['z']) in SOLID:
            if not self.recent_land or math.dist(self.recent_land[-1],point(s))>.9:
                self.recent_land.append(point(s))
        self.swimming=wet
        self.update_dry(s,mem,wet)

    def _wet_ahead(self,s,d=0,reach=2.4):
        # Check the full stride, not just a single block centre.
        for r in (.65,1.2,1.75,2.35,3.,3.65,4.4,5.1):
            if r>reach:break
            q=self.column(s,d,r)
            if 8 in q[1:5] or 7 in q[2:5] or (q[2]==1 and 7 in q[:2]):
                return True
        return False

    @staticmethod
    def _dry_footing(q):
        return (q[4]==1 and 8 not in q[1:5] and
                ((q[3] in SOLID and q[5]==1) or
                 (q[3]==1 and (q[2] in SOLID or (q[2]==1 and q[1] in SOLID)))))

    def _wide(self,s,d,r):
        # Two side samples discourage running or jumping along a one-block rim.
        off=math.degrees(math.atan2(.52,r))
        return all(self._dry_footing(self.column(s,d+t,math.hypot(r,.52))) for t in (-off,off))

    def _edge(self,s,d=0):
        return self.grid is not None and any(not self._wide(s,d,r) for r in (1.1,1.85,2.45))

    def brake_edge(self,s):
        if (not self.swimming and self.grid is not None and not self.braked
                and self.mem.last_macro in ('sprint_jump','forward_jump')
                and self.cell(s,s['x'],s['y']-1,s['z'])==1
                and (self._wet_ahead(s) or self.column(s)[:4]==[1]*4)):
            self.braked=True
            return self.note('避险','起跳后前方临水或悬空，松开前进键等落地','sneak')

    def _land_score(self,s,d,inland=False):
        # Rank traversable corridors up to five blocks. Consider short jumps
        # across single leaf gaps, retaining a penalty for unsupported ledges.
        end=project(s,d,4)
        score=-abs(d)*.011-(5 if self._edge(s,d) else 0)
        if self.task.name=='explore' and self.birth:
            score+=1.8*(math.dist(end,self.birth)-math.dist(point(s),self.birth))
        score-=self.trail_cost(s,d)
        if self.recent_land:
            score+=1.35*min(math.dist(a,end) for a in self.recent_land)
        if self.water_memory:
            score+=(3 if inland else 1.2)*min(5,min(math.dist(end,a) for a in self.water_memory))
        gap=0
        for r in (.75,1.25,1.85,2.45,3.25,4.25,5.25):
            q=self.column(s,d,r)
            if 8 in q[1:5] or 7 in q[2:5] or (q[2]==1 and 7 in q[:2]):
                return score-(70 if r<=2.45 else 18)
            if q[4]!=1:
                return score-(27 if r<1.9 else 2)
            if q[:4]==[1]*4:
                gap+=1
                if gap>=2:return score-(22 if r<=2.45 else 5)
                score-=2
            elif q[3]!=1 and q[5]!=1:
                return score-14
            else:score+=2
        return score

    def _new_course(self,s,inland=False,avoid_front=False):
        def merit(d):
            score=self._land_score(s,d,inland)
            # Prefer a single macro to two turns when corridors are comparable.
            if abs(d) not in (0,15,60,120,180):score-=.65
            if avoid_front and abs(d)<45:score-=32
            if self.recovery_no:
                score-=.035*abs(delta(d-105*self.recovery_no))
            return score
        off=max(ANGLES,key=merit)
        self.escape_yaw=s['yaw']+off
        self.lane=self.escape_yaw
        self.travel=self.scan_index=0
        self.escape_origin=point(s)
        return off

    def goal_strides(self,s,goal):
        """Rank single-macro landings, never route through a corner or a liquid."""
        if self.terrain is None or self.landing is not None:
            return
        for d in (0,15,-15,60,-60,30,-30,45,-45,75,-75,90,-90):
            if self.hazard(s,d) or self._wet_ahead(s,d):
                continue
            cells, issue = self.terrain.straight(s,s['yaw']+d,1.85,{})
            if not cells or issue:
                continue
            x,z=project(s,d,1.52)
            height=next((y for a,y,b in reversed(cells)
                         if a==math.floor(x) and b==math.floor(z)), None)
            if height is None:
                continue
            end=(x,height,z)
            cost=math.hypot(goal[0]-x,goal[2]-z)+.3*abs(height-s['y'])
            cost+=.28*self.trail_cost(s,d)+.3*self.terrain.bank_cost(cells[-1])
            cost+=abs(d)/105+(.35 if d and abs(d) not in (15,60) else 0)
            yield cost,d,end

    def pursuit_route(self,s,goal,drop):
        """Compare a checked flank with clearing. Never steer to a hidden entity."""
        if self.terrain is None or self.swimming or self.landing:
            return
        if self.low_roof is not None:
            return self.clear_low_roof(s)
        if self.escape_yaw is not None and self.escape_origin and (
                self.mem.decisions < self.escape_until and math.dist(point(s),self.escape_origin)<.35):
            return
        x,y,z=self.terrain.origin
        roof=(self.terrain.block(x,y+2,z) in (3,4) and
              any(self.column(s,0,r)[3] in SOLID for r in (.55,.95,1.25)))
        _,issue=self.terrain.straight(s,s['yaw'],1.85,{})
        if issue not in ('wall','corner') and not self.blocked:
            return
        # One mild stall on an otherwise clear step can just need a jump.
        if not (issue or roof or self.blocked>=2):
            return
        # Estimate through re-equipping, in game ticks at the teacher repeat (8).
        up=max(0,math.ceil((s['pitch']+70)/15)) if roof else 0
        clear=8*(up+len(expand('chop',s,8))+int(roof))
        if not drop and s['wooden_sword']:
            clear+=8*len(expand('equip_sword',s,8))
        def turns(angle):
            a=abs(delta(angle))
            big=int((a+20)//60)
            return big+round(abs(a-60*big)/15)
        options=[]
        target=(goal[0],goal[2])
        here=math.dist(point(s),target)
        for score,d,end in self.goal_strides(s,goal):
            if abs(d)<30 or self.trail_cost(s,d)>=30:
                continue
            # Side edges of the player's body must fit through the corridor.
            yaw=s['yaw']+d
            a=math.radians(yaw)
            if any(self.terrain.straight(dict(s,x=s['x']+side*math.cos(a),
                          z=s['z']+side*math.sin(a)),yaw,1.85,{})[1]
                   for side in (-.28,.28)):
                continue
            at=(end[0],end[2])
            dist=math.dist(at,target)
            if dist>here+.9:
                continue
            # Include one stride, camera work, and any extra approach distance.
            ticks=8*(turns(d)+1+turns(bearing(at,target)-yaw)
                     +math.ceil(max(0,dist-here)/1.52)+int(abs(s['pitch'])>30))
            if ticks<clear:
                options.append((ticks+6*score,ticks,d,end))
        self.step_note.update(clear_ticks=clear,roof=roof,flanks=len(options),issue=issue)
        if options:
            _,ticks,d,end=min(options)
            self.step_note.update(flank_ticks=ticks)
            # A failure in the old heading must not veto the new bearing.
            self.escape_origin=point(s)
            self.escape_yaw=s['yaw']+d
            self.escape_until=self.mem.decisions+6
            self.step_note.update(landing=end,heading=self.escape_yaw)
            self.queue.clear()
            turn=self._turn_towards(s,self.escape_yaw)
            return self.note('追猎绕障',f'保留目标，侧绕约 {ticks} 刻，清障约 {clear} 刻',turn)
        if self.blocked and roof:
            return self.clear_low_roof(s)

    def commit_stride(self,s,d,end,why):
        self.escape_origin=point(s)
        self.escape_yaw=s['yaw']+d
        self.escape_until=self.mem.decisions+6
        self.step_note.update(landing=end,heading=self.escape_yaw)
        self.queue.clear()
        return self.relocate(s,'绕障',why)

    def _direct_step(self,s,phase,why):
        if abs(s['pitch'])>30:return self.note(phase,'恢复行走视野','look_level')
        q=self.column(s)
        leap=(self.blocked or q[3]!=1 or q[:4]==[1]*4)
        if q[4]!=1 or (q[3]!=1 and q[5]!=1):
            dig=self.try_step_cut(s)
            if dig:return dig
        if leap and q[4]!=1 and self.aim_log and self.aim_log.get('type') in SOFT and self.aim_log['distance']<=2.25 and self.chip<3:
            return self.note(phase,'清除面前近处阻挡','chop')
        return self.note(phase,why,'forward_jump' if leap else 'forward')

    def relocate(self,s,phase,why):
        inland=self.landing is not None
        if self.grid is None or self.mem.decisions>=self.escape_until:
            if inland:
                self.shore_event='离岸超时，未确认远离'
                self.lane=s['yaw']
            self.landing=self.escape_yaw=None
            return None
        if inland:
            here=point(s)
            self.dry_checks+=1
            far=math.dist(here,self.landing)>=5.0
            if far and all(math.dist(here,a)>4.5 for a in self.water_memory) and not self._wet_ahead(s):
                self.shore_event='已向内陆移动至少 5 格'
                self.landing=self.escape_yaw=None
                self.lane=s['yaw']
                return None
        elif self.escape_origin and math.dist(point(s),self.escape_origin)>=4:
            self.escape_yaw=None
            self.lane=s['yaw']
            return None
        # Four camera actions are not four movement failures. If the chosen
        # corridor is dry, test it before handing control to recovery.
        if self.blocked>=2:
            return self._break_isolation(s)
        if self.escape_yaw is None:
            self._new_course(s,inland,not inland)
        if self.looks>=4:
            d=delta(self.escape_yaw-s['yaw'])
            if self._wet_ahead(s,d) or self.hazard(s,d) or self.column(s,d)[4]!=1:
                return self._break_isolation(s)
        turn=self._turn_towards(s,self.escape_yaw)
        if turn:
            return self.note(phase,why,turn)
        if self._wet_ahead(s) or self.column(s)[4]!=1 or self.column(s)[:4]==[1]*4:
            self._new_course(s,inland,True)
            turn=self._turn_towards(s,self.escape_yaw)
            if turn and self.looks<4:
                return self.note(phase,'重新选择远离水或陡坎的通道',turn)
            if self._wet_ahead(s) or self.column(s)[:4]==[1]*4:
                if not self._wet_ahead(s,180) and not self.hazard(s,180):
                    return self.note(phase,'远离临水边缘，退到有支撑的地面','back')
                return self._break_isolation(s)
        return self._direct_step(s,phase,why)

    def detour(self,s,why):
        if self.grid is None:
            return self.note('绕障',why,'turn_right_big')
        if self.step_goal and self.landing is None and not self.swimming:
            # Keep the resource fixed. A detour only changes the next landing.
            options=[opt for opt in self.goal_strides(s,self.step_goal) if opt[1]]
            if options:
                _,d,end=min(options)
                step=self.commit_stride(s,d,end,why+'，从可走侧接近目标')
                if step:
                    return step
        self.queue.clear()
        self.escape_until=self.mem.decisions+8
        self._new_course(s,self.landing is not None,True)
        turn=self._turn_towards(s,self.escape_yaw)
        if turn and self.looks<4:
            return self.note('绕障',why+'，改走有落脚点的方向',turn)
        if self.hazard(s) or self._wet_ahead(s):
            if not self.hazard(s,180) and not self._wet_ahead(s,180):
                return self.note('绕障','退到有支撑的地面','back')
            return self._break_isolation(s)
        return self._direct_step(s,'绕障','换向后试走')

    def _escape_ray(self,s,d):
        """Rate a walkable lane or a visible crossing. Never relax lava or cliff checks."""
        wet=False
        shore=None
        run=0.
        for r in (.65,1.,1.4,1.8,2.25,2.7,3.1,3.55,4.,4.5,5.,5.5,6.):
            q=self.column(s,d,r)
            if 8 in q or q[:4]==[1]*4 or q[4] not in (1,7):break
            if q[3] not in (1,7) and q[5]!=1:break
            water=7 in q[2:5] or (q[2]==1 and 7 in q[:2])
            if water:
                if shore is not None or q[4]==7:break
                wet=True
            else:
                if wet and shore is None:shore=r
                run=r
        # A bank behind the water, or a dry landing with head clearance.
        if wet and shore is None:
            if run<2:return None
            wet=False
        if run<1.8:return None
        return run,shore if wet else None

    def clear_low_roof(self,s):
        """A one-block rise needs space above both the take-off and landing."""
        if self.grid is None or self.swimming:
            self.low_roof=None
            return None
        x,y,z=(math.floor(s[k]) for k in 'xyz')
        block=(x,y+2,z)
        if self.low_roof is None:
            if self.blocked<1:return None
            if not any(self.column(s,0,r)[3] in SOLID for r in (.55,.95,1.25)):return None
        ok=(self.cell(s,x,y-1,z) in SOLID and self.cell(s,x,y+2,z) in (3,4)
            and self.cell(s,x,y+3,z) not in (7,8,9) and self.ledge_tries.get(block,0)<2)
        if ok and self.low_roof in (None,block):
            self.low_roof=block
            if s['pitch']>-70:
                return self.note('窄岸脱困','起跳处有低矮的泥土或树叶，抬头检查','look_up')
            self.ledge_tries[block]=self.ledge_tries.get(block,0)+1
            self.ledge_event='清除低顶'
            return self.note('窄岸脱困','清理压住起跳位置的低顶，保留脚下方块','chop')
        if self.low_roof is not None:
            self.low_roof=None
            self.blocked=0
            return self.note('窄岸脱困','回到平视，重新确认台阶净空','look_level')

    def _ledge_exit(self,s):
        """No long corridor: open one adjacent dry step, checking each block again."""
        x,y,z=(math.floor(s[k]) for k in 'xyz')
        if self.cell(s,s['x'],s['y']-1,s['z']) not in SOLID:return None
        choices=[]
        for dx,dz in ((0,1),(1,0),(0,-1),(-1,0)):
            cx,cz=x+dx,z+dz
            center=(cx+.5,cz+.5)
            yaw=bearing(point(s),center)
            off=delta(yaw-s['yaw'])
            dist=math.dist(point(s),center)
            q=self.column(s,off,dist)
            back=self.column(s,off,dist+.88)
            if 8 in q or 7 in q[2:] or 8 in back or 7 in back[2:5] or back[:4]==[1]*4:continue
            up=q[3] in SOLID
            if not up and q[2] not in SOLID:continue
            # Keep a step underfoot. Only remove blocks above the landing.
            todo=[(cx,y+h,cz) for h in (1,2) if (up or h==1) and q[h+3] in SOLID]
            if any(self.ledge_tries.get(c,0)>=3 for c in todo):continue
            if self.ledge_tries.get((cx,y,cz),0)>=2:continue
            if up and self.cell(s,s['x'],y+2,s['z'])!=1:continue
            cost=abs(off)/90+len(todo)*2+3*sum(q[c[1]-y+3] in (0,5) for c in todo)
            if self.water_memory:cost-=min(3,min(math.dist(a,center) for a in self.water_memory))
            if self.ledge_target==(cx,y,cz):cost-=12
            choices.append((cost,(cx,y,cz),yaw,dist,todo,up))
        if not choices:return None
        _,target,yaw,dist,todo,up=min(choices)
        self.ledge_target=target
        turn=self._turn_towards(s,yaw)
        aligned=tuple(map(math.floor,project(s,0,dist)))==(target[0],target[2])
        if turn and not (todo and aligned and abs(delta(yaw-s['yaw']))<18):
            return self.note('窄岸脱困','对准相邻有支撑的落脚格',turn)
        if todo:
            pos=todo[0]
            pitch=math.degrees(math.atan2(s['y']+1.62-pos[1]-.5,dist))
            look=self._pitch_towards(s,pitch,8.)
            if look:return self.note('窄岸脱困','对准挡住身体或头部的方块，保留脚下台阶',look)
            self.ledge_tries[pos]=self.ledge_tries.get(pos,0)+1
            self.ledge_event='清理 %s 第 %d 次'%(pos,self.ledge_tries[pos])
            return self.note('窄岸脱困',self.ledge_event+'，下一步核对方块变化','chop')
        if abs(s['pitch'])>20:return self.note('窄岸脱困','通道已清开，恢复平视','look_level')
        # Check the actual 15-degree quantized heading before moving.
        for r in (.55,1.,1.5,1.85):
            q=self.column(s,0,r)
            if 8 in q or 7 in q[2:5] or q[:4]==[1]*4:
                self.ledge_tries[target]=2
                self.ledge_target=None
                return None
        self.ledge_tries[target]=self.ledge_tries.get(target,0)+1
        self.ledge_event='台阶净空已复核'
        self.ledge_target=None
        return self.note('窄岸脱困','仅前进一格，复核新站位','forward_jump' if up else 'forward')

    def _exit_risk(self,s,offset,water):
        # The route may be clear over 1.85 blocks yet end over a pit
        # before the macro can stop. Recheck both new and retained bearings.
        if self.terrain is None or self.swimming:return
        jump=water or self.blocked or self.column(s,offset)[3]!=1
        return stride_risk(self.terrain,dict(s,yaw=s['yaw']+offset),
                           'forward_jump' if jump else 'forward')

    def _break_isolation(self,s):
        """Commit to an exit until actual displacement, rather than renewing a turn timer."""
        here=point(s)
        if self.recovery_anchor is None:
            self.recovery_anchor=here
            self.recovery_level=1
            self.failed_bearings.clear()
            # Long-term trail and resource locks survive a short local escape.
            self.escape_yaw=None
        if self.cross_yaw is not None:
            if self.mem.last_macro in MOVE:
                self.leg_moves+=1
            stalled=self.leg_moves>=3 and math.dist(here,self.recovery_anchor)<2.
            # A previously dry route can now end at the pool. Do not run
            # past its last dry block merely because it was clear at the start.
            off=delta(self.cross_yaw-s['yaw'])
            ends_in_water=not self.cross_water and self._wet_ahead(s,off,reach=1.85)
            risk=self._exit_risk(s,off,self.cross_water)
            if risk:self.step_note['exit_rejected']=risk
            if self.blocked>=2 or stalled or self.loop_event or ends_in_water or risk:
                self.failed_bearings.append(self.cross_yaw)
                self.cross_goal=self.cross_yaw=None
                self.recovery_level=min(3,self.recovery_level+1)
        if self.cross_yaw is None:
            options=[]
            for d in ANGLES:
                q=self.column(s,d)
                stale=any(abs(delta(s['yaw']+d-a))<36 for a in self.failed_bearings)
                cost=abs(d)/75+12*stale
                if self.recovery_level==1 and abs(d)<40:cost+=3
                ray=self._escape_ray(s,d)
                if not ray:continue
                run,shore=ray
                if self._exit_risk(s,d,shore is not None):continue
                if shore is None and self._wet_ahead(s,d,reach=1.85):continue
                if shore is None and self._edge(s,d):cost+=5
                if shore is not None and not self._wide(s,d,shore+.4):cost+=4
                target=project(s,d,min(run,4.5))
                cost+=self.trail_cost(s,d)
                if self.recent_land:
                    cost-=min(3,min(math.dist(target,a) for a in self.recent_land))
                if self.water_memory:
                    cost-=.65*min(5,min(math.dist(target,a) for a in self.water_memory))
                # At first prefer dry ground. Once dry exits have failed, a
                # short crossing beats returning to an already tried corridor.
                if shore is not None:cost+=(6,2,-4)[self.recovery_level-1]+.4*shore
                options.append((run-cost,d,shore or run,shore is not None))
            if not options:
                move=self._ledge_exit(s)
                if move:return move
                return self.note('脱困','没有可安全开出的台阶，不盲跳入海或悬崖','sneak')
            self.ledge_target=None
            _,d,r,self.cross_water=max(options)
            self.cross_yaw=s['yaw']+d
            self.cross_goal=project(s,d,r)
            self.leg_moves=0
        turn=self._turn_towards(s,self.cross_yaw)
        if turn:
            if self.recovery_level>=2 and abs(delta(self.cross_yaw-s['yaw']))>165 and not self.cross_water:
                if (not self.hazard(s,180) and not self._wet_ahead(s,180)
                        and self.column(s,180)[4]==1
                        and (not self.terrain or not stride_risk(self.terrain,s,'back'))):
                    return self.note('脱困','前路受阻，沿干地后退','back')
            return self.note('脱困','锁定对岸方向' if self.cross_water else '锁定新的落脚方向',turn)
        self.lane=s['yaw']
        q=self.column(s)
        if any(8 in c or c[:4]==[1]*4 or c[4] not in (1,7)
               for c in (self.column(s,0,r) for r in (.65,1.25,1.85))):
            self.failed_bearings.append(self.cross_yaw)
            self.cross_yaw=self.cross_goal=None
            self.recovery_level=min(3,self.recovery_level+1)
            if self.aim_log and self.aim_log.get('type') in SOFT and self.chip<3:
                return self.note('脱困','清除挡住落脚点的障碍','chop')
            return self.note('脱困','落脚方向受阻，换向复核','turn_left_big')
        if not self.cross_water and self._wet_ahead(s,reach=1.85):
            self.failed_bearings.append(self.cross_yaw)
            self.cross_goal=self.cross_yaw=None
            return self.note('脱困','转向后的实际通道临水，停步重选','sneak')
        if self.cross_water:
            # The executed yaw can be several degrees off the selected ray.
            ray=self._escape_ray(s,0)
            if not ray or (ray[1] is None and self._wet_ahead(s)):
                self.failed_bearings.append(self.cross_yaw)
                self.cross_yaw=self.cross_goal=None
                return self.note('脱困','当前方向看不到安全对岸，放弃盲跳','turn_left')
            self.shore_goal=self.cross_goal
            return self.note('主动涉水','干地通道受限，朝选定水道前跳','forward_jump')
        if self.recovery_level>=2 and self.blocked and self.aim_log and self.aim_log.get('type') in SOFT and self.chip<3:
            return self.note('脱困','试跳无效，清理近处障碍','chop')
        return self.note('脱困','沿新方向离开原地，按位移复核','forward_jump' if self.blocked or q[3]!=1 else 'forward')

    def _bank_commit(self,s):
        """Hold forward+jump across strokes near a bank. Turning releases both keys."""
        here=point(s)
        if self.bank_yaw is not None and self.bank_strokes>=4:
            # We were still in water after 32 ticks. Use actual displacement,
            # not oscillating vertical height, to assess this attempt.
            if math.dist(here,self.bank_start)<1.25:
                self.bank_failed.append(self.bank_yaw)
                self.shore_event='连续前跳未能靠岸，改试另一段岸线'
            self.bank_yaw=None
        if self.bank_yaw is None:
            options=[]
            for d in ANGLES:
                for r in (.65,1.,1.4,1.85,2.3,2.8,3.5,4.25,5.,6.):
                    q=self.column(s,d,r)
                    if 8 in q[1:5] or q[4] not in (1,7) or q[:4]==[1]*4:break
                    if ((q[2] in SOLID and q[3:5]==[1,1]) or
                            (q[3] in SOLID and q[4:6]==[1,1])):
                        distance=r+abs(d)/90+(0 if self._wide(s,d,r+.4) else 2)
                        # Prefer a strip of solid ground with room to continue.
                        for step in (r+.8,r+1.6):
                            b=self.column(s,d,step)
                            if 8 in b[1:5] or b[:4]==[1]*4:distance+=6
                            elif b[4]!=1 or 7 in b[2:5]:distance+=1
                        if any(abs(delta(s['yaw']+d-bad))<40 for bad in self.bank_failed):
                            distance+=9
                        options.append((distance,d,r))
                        break
                    if q[3] not in (1,7):break
            if not options:return None
            _,d,r=min(options)
            self.bank_yaw=s['yaw']+d
            self.bank_strokes=0
            self.bank_start=here
            self.shore_goal=project(s,d,r)
            self.shore_min=r
            self.missed_shore=0
        turn=self._turn_towards(s,self.bank_yaw)
        if turn and not self.bank_strokes:
            return self.note('上岸','一次对准落脚点，避免每次起跳后转向',turn)
        # Abort a stale heading if a wall, lava or a sudden drop blocks the approach.
        for r in (.65,1.2,1.8):
            q=self.column(s,0,r)
            if 8 in q[1:5] or q[:4]==[1]*4 or q[4] not in (1,7):
                self.bank_failed.append(self.bank_yaw)
                self.bank_yaw=self.shore_goal=None
                return None
        self.bank_strokes+=1
        return self.note('上岸','保持方向，连续前跳上岸（第 %d 次）'%self.bank_strokes,'forward_jump')

    def air_rescue(self,s,p):
        """Turning macros release jump. Recover breath before all shore steering."""
        if s['air']>=300:
            if self.dive_y is not None:self.water_event='已换气，重新检查岸线'
            self.dive_y=self.roof_turn=None
            self.stalled_rise=0
            return None
        if self.dive_y is not None and self.mem.last_macro=='forward_jump' and s['y']-self.dive_y<.05:
            self.stalled_rise+=1
        else:self.stalled_rise=0
        self.dive_y=s['y']
        self.water_event='空气不足，优先上浮'
        # A proven low ceiling is the only exception to uninterrupted strokes.
        # Recheck the opening after each stroke. Never chain underwater turns.
        if self.grid is not None and self.stalled_rise>=2 and any(
                v in SOLID for v in self.column(s,0,0)[4:6]):
            for d in ANGLES:
                lane=[self.column(s,d,r) for r in (.6,1.2,1.8)]
                if any(8 in q or q[3] not in (1,7) or q[4] not in (1,7) for q in lane):continue
                if lane[-1][5] not in (1,7):continue
                self.roof_turn=s['yaw']+d
                turn=self._turn_towards(s,self.roof_turn)
                if turn:
                    self.water_event='顶上受阻，侧向寻找开口'
                    return self.note('上浮换气','连续两次未升高且头顶有阻挡，转向通畅水柱',turn)
                break
        return self.note('上浮换气','空气未满，持续按住跳跃和前进，暂缓转向与挖岸','forward_jump')

    def water_route(self,s,p):
        self.water_tries+=1
        rescue=self.air_rescue(s,p)
        if rescue:return rescue
        if self.mem.last_macro in TURNS and self.swimming:
            self.water_event='转向后补一次划水'
            return self.note('上岸','避免连续转头松开跳跃键，先保持浮力','forward_jump')
        now=self.mem.decisions
        ray=p.get('ray') or {}
        # Switch only after a measured loop in the water. Dry land cancels
        # the sequence immediately. Do not turn again merely because an old
        # exclusion sector overlaps a newly verified landing direction.
        if self.grid is not None and (self.bank_yaw is not None or self.loop_event or self.bank_failed):
            move=self._bank_commit(s)
            if move:return move
        # Shelves above water can be too high for a swimming jump. Mine a
        # foothold at the impact point, then actually try it before abandoning it.
        if self.blocked>=2 and self.mem.last_macro!='chop' and s['air']>170:
            can_cut=ray.get('type') in SOFT or (ray.get('type')=='stone' and s['hand']=='wooden_pickaxe')
            if can_cut and ray.get('distance',99)<2.3 and self.bank_attempts<3:
                self.bank_attempts+=1
                self.shore_event='尝试开台阶'
                return self.note('上岸','连续前跳受阻，清出靠岸台阶','chop')
        if self.mem.last_macro=='chop' and self.bank_attempts:
            self.blocked=0
            return self.note('上岸','试跳验证刚才清出的台阶','forward_jump')
        if self.shore_goal is not None:
            dist=math.dist(self.shore_goal,point(s))
            if dist<self.shore_min-.18:
                self.shore_min=dist
                self.missed_shore=0
            elif self.mem.last_macro in MOVE:self.missed_shore+=1
        if self.loop_event or self.blocked>=2 or self.missed_shore>=5:
            self.shore_exclude.append((s['yaw'],*point(s),now+100))
            self.shore_goal=None
            self.missed_shore=0
            self.shore_event='避开无进展的岸向'
        def rejected(d):
            return any(now<until and math.hypot(s['x']-x,s['z']-z)<4 and
                       abs(delta(s['yaw']+d-yaw))<40 for yaw,x,z,until in self.shore_exclude)
        if self.grid is not None and self.shore_goal is None:
            exits=[]
            for d in ANGLES:
                if rejected(d):continue
                for r in (1.1,1.65,2.,2.7,3.4,4.25,5.25,6.):
                    q=self.column(s,d,r)
                    if q[4] not in (1,7) or 8 in q[2:5]:break
                    if (q[2] in SOLID and q[3:5]==[1,1]) or (q[3] in SOLID and q[4:]==[1,1]):
                        # Choose a bank with dry land behind it, not a single block.
                        dry=sum(self._dry_footing(self.column(s,d,r+k)) for k in (.85,1.65))
                        # Avoid a thin lip with a drop or deep water on both sides.
                        if not self._wide(s,d,r+.4):dry-=1
                        exits.append((r+abs(d)/90-1.4*dry,d,r))
                        break
                    if q[3] not in (1,7):break
            if exits:
                _,d,r=min(exits)
                self.shore_goal=project(s,d,r)
                self.shore_min=r
                self.missed_shore=0
        if self.shore_goal is not None:
            target=bearing(point(s),self.shore_goal)
            if math.dist(point(s),self.shore_goal)<.5:
                self.shore_goal=None
                target=s['yaw']
            turn=self._turn_towards(s,target)
            if turn and self.looks<4:
                return self.note('上岸','对准已锁定的干岸',turn)
        elif self.recent_land and self.water_tries>=4 and not self.loop_event:
            for dry in reversed(self.recent_land):
                off=delta(bearing(point(s),dry)-s['yaw'])
                if math.dist(dry,point(s))>1.5 and not rejected(off):
                    turn=self._turn_towards(s,s['yaw']+off)
                    if turn and self.looks<3:return self.note('上岸','无可见出口，回到最近的陆地方向',turn)
                    break
        if self.shore_goal is None and rejected(0) and self.looks<3:
            for d in (60,-60,120,-120,180):
                if not rejected(d):
                    return self.note('上岸','换到未受阻的岸向','turn_right_big' if d>0 else 'turn_left_big')
        return self.note('上岸','朝岸边连续前跳','forward_jump')
