"""V20 trail, blocked edges and dry exits adapted to the 33-action teacher."""
from collections import Counter, deque
import math

from mc_rl.woodcraft import target_angles, wrap, face_cell

def tile(p):
    return tuple(map(math.floor,p))


def xy(s):
    return s['x'],s['z']


def project(s,d,r):
    a=math.radians(s['yaw']+d)
    return s['x']-math.sin(a)*r,s['z']+math.cos(a)*r


class DryTravel:
    def reset_dry(self):
        self.trail=deque(maxlen=160)
        self.visit=Counter()
        self.last_visit={}
        self.walked=0
        self.failed_edges={}
        self.exit_origin=self.exit_goal=self.exit_heading=None
        self.exit_until=self.next_exit=0
        self.exit_note=''
        self.cut_goal=self.cut_cell=None
        self.cut_expiry=0
        self.open_lane=None
        self.cut_tries=Counter()
        self.cut_bad={}
        self.cut_note=''
        self.foot_errors=deque(maxlen=12)

    def update_dry(self,s,mem,wet):
        self.exit_note=self.cut_note=''
        if self.open_lane:
            where,yaw,proposed=self.open_lane
            self.open_lane=None
            if (not wet and mem.last_macro==proposed and math.dist(where,xy(s))>=.15
                    and abs(wrap(yaw-s['yaw']))<9):
                self.lane=yaw
                self.travel=self.scan_index=0
                if self.escape_yaw is not None and self.landing is None:
                    self.escape_yaw=yaw
                self.cut_note='已向清开的通道移动，沿新方向搜索'
        now=mem.ticks
        self.failed_edges={p:end for p,end in self.failed_edges.items() if end>now}
        if wet:
            self.exit_goal=self.exit_origin=self.cut_goal=None
            return
        if self.cut_goal and (mem.decisions>self.cut_expiry or
                              mem.last_macro not in ('look_up','look_down','chop','equip_pickaxe','turn_left','turn_right',
                                                     'turn_left_big','turn_right_big')):
            self.cut_goal=None
        if mem.last_macro in ('forward','forward_jump','sprint_jump') and self.blocked:
            a,b=tile(xy(s)),tile(project(s,0,1.2))
            if a!=b and self.blocked>=2:
                self.failed_edges[(a,b)]=now+88
                self.foot_errors.append((a,b,now))
        pt=tile(xy(s))
        # Distance from the start is not proof of reaching a branch waypoint.
        # Respect the hard timeout and the normal emergency handlers.
        branches=self.guard.exits.branches
        following=bool(branches.route) and now<branches.until
        if self.exit_origin is not None and (now>=self.exit_until or
                (not following and math.dist(xy(s),self.exit_origin)>=12 and self.visit[pt]==0)):
            self.exit_origin=self.exit_goal=None
            self.exit_heading=None
        if self.trail and pt==self.trail[-1][0]:
            return
        self.walked+=1
        gap=self.walked-self.last_visit.get(pt,self.walked)
        self.last_visit[pt]=self.walked
        if len(self.trail)==self.trail.maxlen:
            stale=self.trail[0][0]
            self.visit[stale]-=1
            if not self.visit[stale]:del self.visit[stale]
        self.visit[pt]+=1
        self.trail.append((pt,round(s['y']),bool(s.get('sky')),xy(s)))
        if self.walked<self.next_exit or self.exit_origin is not None:return
        trail=list(self.trail)
        dense=len(trail)>=28 and len({t[0] for t in trail[-28:]})<=15
        circuit=10<=gap<len(trail) and max(math.dist(xy(s),t[3]) for t in trail[-gap:])>=5
        if not (dense or circuit):return
        self.exit_note='足迹闭环' if circuit else '反复经过同一区域'
        self.exit_origin=xy(s)
        self.exit_until=now+560
        self.next_exit=self.walked+14
        self.exit_heading=None
        self.exit_goal=None
        # Like V20, keep a previously reached open ledge as an exit hint.
        prior=[t for t in trail[:-min(28,gap or 28)] if 4<=math.dist(t[3],xy(s))<=8]
        if prior:
            self.exit_goal=max(prior,key=lambda t:(t[2],-self.visit[t[0]],t[1]))[3]

    def trail_cost(self,s,d):
        start=tile(xy(s))
        near=tile(project(s,d,1.2))
        closed=(start,near) in self.failed_edges
        passes=sum(min(3,self.visit[tile(project(s,d,r))]) for r in (1.3,2.4,3.6,4.7))
        return (38 if closed else 0)+passes*(2.8 if self.exit_origin else .85)

    def leave_loop(self,s):
        """Choose a dry flank, then turn and recheck it. Never translate sideways blindly."""
        if self.exit_origin is None or self.terrain is None or self.landing or self.cross_yaw is not None:
            return
        # Local ground search only on a real circuit. Retain the heading
        # heuristic for empty search results, water recovery and short probes.
        if not self.approach.exit:
            step=self.guard.exits.step(self,s,'loop')
            if step or self.exit_origin is None:return step
        if self.exit_goal and math.dist(self.exit_goal,xy(s))<1.7:
            self.exit_goal=None
            self.exit_heading=None
        if self.exit_heading is None or self.blocked>=2 or self.loop_event:
            choices=[]
            for d in range(-165,181,15):
                cells,problem=self.terrain.straight(s,s['yaw']+d,1.85,{})
                if not cells or problem or self._wet_ahead(s,d):continue
                if (self.terrain.start,cells[0]) in self.guard.exits.fail:continue
                dest=project(s,d,4.2)
                score=math.dist(dest,self.exit_origin)-self.trail_cost(s,d)-abs(d)/65
                score+=2*(cells[-1][1]-self.terrain.start[1])-self.terrain.bank_cost(cells[-1])
                if self.exit_goal:score-=.8*math.dist(dest,self.exit_goal)
                if self.blocked>=2 and abs(d)<35:score-=16
                choices.append((score,d))
            if not choices:
                self.exit_heading=None
                return
            self.exit_heading=s['yaw']+max(choices)[1]
        turn=self._turn_towards(s,self.exit_heading)
        if turn:
            return self.note('离开环路','避开最近走过的通道，转向可落脚的另一侧',turn)
        cells,problem=self.terrain.straight(s,s['yaw'],1.85,{})
        if (not cells or problem or self._wet_ahead(s)
                or (self.terrain.start,cells[0]) in self.guard.exits.fail):
            self.exit_heading=None
            return
        self.lane=s['yaw']
        self.escape_yaw=None
        jump=any(c[1]>self.terrain.start[1] for c in cells) or self.blocked
        return self.note('离开环路','沿新方向离开，走出四格后仍保留失败路线','forward_jump' if jump else 'forward')

    def try_step_cut(self,s):
        """Open a two-cell corridor over the next step, preserving its support."""
        if self.terrain is None or self.swimming or self.cut_goal or self.landing or self.looks>=3:return
        floor=math.floor(s['y'])
        if abs(s['y']-floor)>.12:return
        if self._wet_ahead(s,reach=1.85):return
        for r in (.45,.75,1.05,1.35,1.65):
            a,b=tile(project(s,0,r))
            if (a,b)==tile(xy(s)):continue
            col=[self.terrain.block(a,floor+h,b) for h in range(-1,4)]
            if 7 in col or 8 in col:return
            rise=col[1] in (2,3,4,5,6,9)
            if not rise and (col[1]!=1 or col[0] not in (2,3,4,5,6,9)):return
            if col[2]==1 and (not rise or col[3]==1):continue
            if rise and self.cell(s,s['x'],floor+2,s['z'])!=1:
                return self.clear_low_roof(s)
            key=(a,floor,b)
            if self.cut_bad.get(key,0)>self.mem.ticks:return
            self.cut_goal=key
            self.cut_expiry=self.mem.decisions+14
            return self.continue_cut(s)

    def continue_cut(self,s):
        if not self.cut_goal or self.terrain is None:return
        a,y,b=self.cut_goal
        t=self.terrain
        def refuse():
            self.cut_bad[a,y,b]=self.mem.ticks+96
            self.cut_goal=self.cut_cell=None
            return None
        yaw,_,dist=target_angles(a+.5-s['x'],0,b+.5-s['z'])
        if self.swimming or dist>2.45 or y!=math.floor(s['y']) or self.mem.decisions>self.cut_expiry:
            return refuse()
        up=t.block(a,y,b)!=1
        if t.block(a,y+int(up)-1,b) not in (2,3,4,5,6,9):return refuse()
        if up and self.cell(s,s['x'],y+2,s['z'])!=1:return refuse()
        heads=[(a,y+h,b) for h in range(1,2+int(up))]
        todo=[k for k in heads if t.block(*k)!=1]
        if any(t.block(*k) not in (3,4,9) or t.block(k[0],k[1]+1,k[2]) in (7,8,9)
               for k in todo):return refuse()
        # No breach into an adjoining pool. Leave the step itself intact.
        for x,h,z in heads:
            if any(t.block(x+i,h,z+j) in (7,8) for i,j in ((0,1),(0,-1),(1,0),(-1,0))):
                return refuse()
        if abs(wrap(yaw-s["yaw"]))>70 or (self.looks>=3 and abs(wrap(yaw-s["yaw"]))>9):return refuse()
        turn=self._turn_towards(s,yaw)
        if turn:return self.note('清障对准','对准前方台阶上方，不挖掉落脚格',turn)
        if todo:
            cell=todo[0]
            self.cut_cell=cell
            if self.cut_tries[cell]>=3:return refuse()
            pitch=target_angles(a+.5-s['x'],cell[1]+.5-s['y'],b+.5-s['z'])[1]
            aim=self._pitch_towards(s,pitch,8)
            ray=self.aim_log or {}
            hit=(ray.get('type') in ('dirt','sand','leaves','grass','gravel')
                 and ray['distance']<2.5 and face_cell(s,ray)==cell)
            if not hit:
                if aim:return self.note('清障对准','检查台阶上方的第 %d 格净空'%(cell[1]-y),aim)
                return refuse()
            self.cut_tries[cell]+=1
            self.cut_note='清除台阶上方第 %d 格，下一步复查'%(cell[1]-y)
            return self.note('清障',self.cut_note,'chop')
        if abs(s['pitch'])>15:
            return self.note('清障复核','上下净空已确认，回正视角','look_level')
        self.cut_goal=self.cut_cell=None
        if self._wet_ahead(s) or self.hazard(s):return refuse()
        move='forward_jump' if up else 'forward'
        self.open_lane=(xy(s),s['yaw'],move)
        return self.note('清障复核','复查净空，移动成功后沿当前通道走',move)

