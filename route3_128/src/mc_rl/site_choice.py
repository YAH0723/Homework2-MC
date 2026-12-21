"""Teacher-only checks for the actual 50 degree placement and shaft macros."""
import math
from mc_rl.dry_travel import project,xy
from mc_rl.fieldwork import site_search


def grounded(e,s):
    t=e.terrain
    if t is None:return True
    return (not e.swimming and abs(s['y']-round(s['y']))<.025
            and t.start==t.origin and t.stand(*t.origin))


def stable(e,s):
    if e.terrain is None:return True
    if not grounded(e,s):return False
    prev=e.at_start
    if prev is None:return e.mem.last_macro not in ('forward_jump','sprint_jump','forward','back')
    return math.dist(xy(s),xy(prev))<.075 and abs(s['y']-prev['y'])<.025


def landing_check(e,s):
    # Start counting shaft displacement only after momentum has died away.
    # Crouching for a short interval cannot fix a half slab or the edge of a pit.
    if e.terrain is None or stable(e,s):
        e.stopping=0
        return
    prev=e.at_start
    if (prev is not None and not e.swimming and math.dist(xy(s),xy(prev))<.075
            and abs(s['y']-prev['y'])<.025 and not grounded(e,s)):
        # Standing still at an edge is not a pending landing. No shaft anchor
        # until the new position independently passes every safety check.
        e.stopping=0
        return site_search(e,s,'已静止但脚下或净空不合格')
    e.stopping+=1
    if e.stopping<=3:
        return e.note('确认落地','仍在移动、悬空或脚下支撑不足，松开方向键等站稳','sneak')
    e.stopping=0
    return e.detour(s,'当前位置无法稳定站立，换实心地面后再开挖')


def footprint(s,d=0):
    x,z=project(s,d,1.62/math.tan(math.radians(50)))
    return math.floor(x),math.floor(s['y']),math.floor(z)


def candidate(t,s,d):
    # The player occupies a 0.6-wide box. Do not place on the edge of the hit face.
    a,y,b=footprint(s,d)
    # Full leaf cubes accept a table on top. Only use them from within a
    # canopy and prefer durable supports. A failed placement still bans this cell.
    support=t.block(a,y-1,b)
    if not t.stand(a,y,b):return
    if support==3:
        if t.block(math.floor(s['x']),y-1,math.floor(s['z']))!=3:return
    elif support not in (2,4,5,6,9):return
    if abs(a+.5-s['x'])<.82 and abs(b+.5-s['z'])<.82:return
    x,z=project(s,d,1.62/math.tan(math.radians(50)))
    margin=min(x%1,1-x%1,z%1,1-z%1)
    if margin<.035:return
    for r in (.2,.5,.75,1.,1.22,1.34):
        i,j=project(s,d,r)
        h=y+math.floor(1.62-r*math.tan(math.radians(50)))
        if t.block(math.floor(i),h,math.floor(j))!=1:return
    return a,y,b,margin


class Workbench:
    def __init__(self):
        self.failed={}
        self.goal=None
        self.pause=0
        self.scans=0

    def result(self,prev,success,now):
        self.goal=None
        if success:
            self.failed.clear()
            self.scans=0
        else:
            self.failed[footprint(prev)]=now+320

    def choose(self,e,s):
        t=e.terrain
        if t is None:
            return e.note('工作台','放置并在下次观察库存','place_table')
        self.failed={q:k for q,k in self.failed.items() if k>e.mem.ticks}
        # If already motionless but missing support/clearance, waiting some
        # more will not change the site. Reposition instead, keeping the veto.
        prev=e.at_start
        stopped=(prev is not None and math.dist(xy(s),xy(prev))<.075
                 and abs(s['y']-prev['y'])<.025 and abs(s['y']-round(s['y']))<.025)
        if not stopped and not stable(e,s) and self.pause<3:
            self.pause+=1
            return e.note('放台选址','松开方向键，等待落地与惯性消失','sneak')
        self.pause=0
        choices=[]
        for d in range(-165,181,15):
            c=candidate(t,s,d)
            if not c or c[:3] in self.failed:continue
            x,y,z,margin=c
            score=margin*2.2-abs(d)/110-.18*t.bank_cost((x,y,z))
            if t.block(x,y-1,z)==3:score-=4
            if c[:3]==self.goal:score+=4
            choices.append((score,d,c[:3]))
        if choices and stable(e,s):
            _,d,self.goal=max(choices)
            self.scans=0
            e.step_note.update(table_site=self.goal,table_avoid=len(self.failed))
            turn=e._turn_towards(s,s['yaw']+d)
            if turn:
                return e.note('放台选址','转向有支撑、没有遮挡的空位',turn)
            if s['pitch'] < -40:
                return e.note('放台选址','先从仰视回正，确保放置宏能低头至 50 度','look_level')
            return e.note('工作台','复核低头 50 度落点与身体不重叠，放置后检查消耗','place_table')
        self.goal=None
        self.scans+=1
        # Both directions can be walkable while neither endpoint permits
        # placement. Bound unsuccessful probes *before* returning a stride.
        if self.scans>=5:
            self.scans=0
            e.step_note['table_escape']=t.start
            return e.detour(s,'连续换位仍无可放位置，改走侧面')
        # Move to a different standing position only over a checked stride.
        for d,op in ((0,'forward'),(180,'back')):
            cells,bad=t.straight(s,s['yaw']+d,1.85,{})
            if (cells and not bad and not e._wet_ahead(s,d) and not e.blocked
                    and all(q[1]==t.start[1] and t.stand(*q) for q in cells)):
                return e.note('放台换位','没有合适支撑面，走到另一处平地再检查',op)
        return e.note('放台换位','先转向再检查侧面落脚点','turn_right_big')
