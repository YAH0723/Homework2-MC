"""Teacher-only safety checks. No new actions, task flags or learner inputs."""
import math
from mc_rl.dry_travel import project, xy
from mc_rl.terrain import SOLID
from mc_rl.contact import encounter

def exposed(t,x,y,z):
    # Never infer lava through an intact floor.
    for h in range(y+1,y-4,-1):
        c=t.block(x,h,z)
        if c in SOLID:return 'floor'
        if c==8:return 'lava'
        if c!=1:return 'unknown'
    return 'drop'


def jump_risk(t,s,length):
    # Sweep the landing and stopping distance, not just the first stair.
    a=math.radians(s['yaw'])
    y=t.origin[1]
    seen=set()
    for i in range(1,math.ceil(length/.18)+1):
        x,z=project(s,0,min(i*.18,length))
        for side in (0.,-.29,.29):
            cell=math.floor(x+side*math.cos(a)),math.floor(z+side*math.sin(a))
            if cell in seen:continue
            seen.add(cell)
            c=exposed(t,cell[0],y,cell[1])
            if c=='lava' or (c=='drop' and side==0):
                return c,cell
    return None


def _dry_exit(t,s,offset):
    """Walk back onto the supporting shelf. Check the whole 0.6-wide footprint."""
    if encounter(t,s,offset,2.3):return False
    y=t.origin[1]
    # Starting from a corner, the centre may briefly pass over an adjacent
    # gap. Require uninterrupted ground contact until centred on the shelf.
    # Sample both sides of every footprint or centre crossing.
    lengths={0.,.8,2.3}
    dx,dz=project(s,offset,1.)
    for pos,v in ((s['x'],dx-s['x']),(s['z'],dz-s['z'])):
        if abs(v)<1e-8:continue
        for edge in (-.3,0.,.3):
            for boundary in range(math.floor(pos)-3,math.floor(pos)+4):
                d=(boundary-pos-edge)/v
                if 0<d<2.3:lengths.add(d)
    points=sorted(lengths)
    for left,right in zip(points,points[1:]):
        x,z=project(s,offset,(left+right)/2)
        touching=False
        for a in range(math.floor(x-.3),math.floor(x+.3)+1):
            for b in range(math.floor(z-.3),math.floor(z+.3)+1):
                floor=t.block(a,y-1,b)
                if floor not in SOLID and floor!=1:return False
                if t.block(a,y,b)!=1 or t.block(a,y+1,b)!=1:return False
                touching|=floor in SOLID
        if not touching:return False
        if left>=.8 and not t.stand(math.floor(x),y,math.floor(z)):return False
    return True


def rim_departure(e,s):
    """A short, revalidated turn commitment, never an exception for the next pit."""
    t=e.terrain
    pending=e.rim_heading
    e.rim_heading=None
    if not t or not t.rim or e.swimming or e.shaft_anchor:return
    if exposed(t,*t.origin)!='drop':return
    now=e.mem.ticks
    if pending:
        cell,heading,until=pending
        if cell!=t.origin or now>until:return
        candidates=[(heading-s['yaw']+180)%360-180]
    else:
        until=now+64
        candidates=[0]+[v for n in range(15,181,15) for v in (n,-n)]
    for offset in candidates:
        if not _dry_exit(t,s,offset):continue
        x,z=project(s,offset,1.7)
        if e.guard.risk((x,z),now):continue
        heading=s['yaw']+offset
        turn=e._turn_towards(s,heading)
        e.step_note.update(rim_support=t.rim,rim_heading=heading)
        if turn:
            e.rim_heading=(t.origin,heading,until)
            return e.note('边缘脱困','脚下仅有边角支撑，转向验证过的平地',turn)
        e.step_note['rim_exit']=True
        return e.note('边缘脱困','整步都能踩到实地，步行离开边缘','forward')


def safe_motion(e,s,move):
    t=e.terrain
    if not t or e.swimming or move not in ('forward','forward_jump','sprint_jump','back'):
        return move
    # The body can still be supported for the first fraction of a step
    # even as its centre crosses another empty column at a corner.
    if (move in ('forward','back') and t.rim and exposed(t,*t.origin)=='drop'
            and _dry_exit(t,s,180 if move=='back' else 0)):
        e.step_note.update(rim_exit=True,rim_support=t.rim)
        return move
    jump=move in ('forward_jump','sprint_jump')
    risk=None
    if jump:
        risk=jump_risk(t,s,6.4 if move=='sprint_jump' else 3.15)
    else:
        # Walking and backing can cross two columns in one macro. Three
        # observed air blocks below the feet means no safe 0/1/2-step landing.
        checked=set()
        for i in range(1,13):
            a,b=map(math.floor,project(s,180 if move=='back' else 0,i*.18))
            if (a,b) in checked:continue
            checked.add((a,b))
            c=exposed(t,a,t.origin[1],b)
            if c in ('lava','drop'):
                risk=c,(a,b)
                break
    if not risk:return move
    if risk==('drop',(t.origin[0],t.origin[2])) and t.rim:
        escape=rim_departure(e,s)
        if escape:return escape
    e.step_note.update(veto_risk=risk,avoid_macro=move)
    e.queue.clear()
    e.guard.exits.pending=None
    e.field.site_heading=None
    e.field.site_attempt=None
    e.open_lane=None
    e.lane=None
    # Record the first edge, so a route does not immediately ask for it again.
    if move!='back':
        cells,_=t.straight(s,s['yaw'],1.85,{})
        if cells:e.guard.exits.fail[t.start,cells[0]]=e.mem.ticks+144
    e._new_course(s,e.landing is not None,True)
    turn=e._turn_towards(s,e.escape_yaw)
    return e.note('危险落点','整段落点可能进入岩浆或深坑，停止前进并换向',turn or 'turn_right_big')


def airborne(e,s):
    if e.swimming or not e.terrain:return False
    x,y,z=e.terrain.origin
    if e.mem.last_macro not in ('forward_jump','sprint_jump'):
        # Continue braking while descending, even after the first brake.
        return bool(e.at_start and s['y']<e.at_start['y']-.1 and
                    e.terrain.block(x,y-1,z)==1 and not e.terrain.rim)
    return abs(s['y']-round(s['y']))>.01 or e.terrain.block(x,y-1,z)==1


class ShaftLight:
    """Settle after placement and reject a torch immediately picked back up."""
    def __init__(self):
        self.pending=None
        self.failed=[]
        self.confirmed=False
        self.align=0

    def observe(self,e,s):
        if e.mem.last_macro=='place_torch' and e.prev and not self.pending:
            self.pending=(e.mem.ticks,e.prev['torch'],e.prev.get('view_brightness'),s['yaw'])
            self.align=0
        if not self.pending:return
        when,count,before,aim=self.pending
        bright=s.get('view_brightness')
        age=e.mem.ticks-when
        if age<16:return
        if s['torch']>=count:
            self.failed.append(aim)
            e.step_note['light_result']='火把回包或未消耗'
        elif age<80:return
        elif before and bright and bright[0]<before[0]+10 and s['light']<=1:
            self.failed.append(aim)
            e.step_note['light_result']='亮度未上升'
        else:
            self.confirmed=True
            e.step_note['light_result']='库存稳定并复核照明'
        self.pending=None

    def choose(self,e,s):
        if self.confirmed:return
        if self.pending:return e.note('复核照明','等掉落物和光照更新，核对火把是否回包','sneak')
        if not s['torch'] or len(self.failed)>=3 or self.align>=12:return
        # Avoid the head-level cell. At 60 degrees downward the first
        # wall must be over .36 blocks away to place at foot level.
        if e.grid is not None and e.cell(s,s['x'],s['y']-1,s['z']) not in SOLID:
            return
        self.align+=1
        if s['pitch'] < -59:
            return e.note('照明对准','解除封顶仰角，让放置动作能向下看足 60 度','look_level')
        choices=[]
        for d in range(-165,181,15):
            yaw=s['yaw']+d
            a=math.radians(yaw)
            lengths=[]
            for v,k in ((-math.sin(a),'x'),(math.cos(a),'z')):
                if abs(v)>1e-6:lengths.append(((1-s[k]%1) if v>0 else s[k]%1)/abs(v))
            gap=min(lengths)
            if gap<.50:continue
            repeated=any(abs((yaw-h+180)%360-180)<40 for h in self.failed)
            choices.append((repeated,abs(d),-gap,d))
        if not choices:return
        _,_,gap,d=min(choices)
        e.step_note['torch_gap']=round(-gap,3)
        turn=e._turn_towards(s,s['yaw']+d)
        if turn:return e.note('照明对准','避开贴脸井壁，改朝有落地支撑的一侧',turn)
        return e.note('庇护照明','沿井壁下格放火把，随后复核库存和亮度','place_torch')
