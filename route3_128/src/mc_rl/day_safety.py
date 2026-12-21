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


def shelf_stop(t,s,offset,*,allow_step=False,settled=False):
    """Cardinal walk to a supported shelf, never a jump out over a void.

    The body must already touch this exact shelf. For a one-block riser
    also require a solid continuation in case the player steps up.
    """
    if not t.rim or abs(s['y']-t.origin[1])>.025:return False
    yaw=(s['yaw']+offset)%360
    if abs(yaw-round(yaw/90)*90)>.01:return False
    dx,dz=round(-math.sin(math.radians(yaw))),round(math.cos(math.radians(yaw)))
    x,y,z=t.origin
    side=s['z']-z if dx else s['x']-x
    # Preserve drift clearance on risers and moving starts. For a settled
    # approach into a full-height stop, the body needs 0.30 on either side.
    narrow = not .32<=side<=.68
    if narrow and (not settled or not .301<=side<=.699):return False
    a,b=x+dx,z+dz
    if (a,y,b) not in t.rim or not t.stand(a,y,b):return False
    if not all(t.block(x,y+h,z)==1 for h in (0,1)):return False
    if t.block(a,y-1,b) not in (2,4,5,6,9):return False
    # Full blocks in the same column arrest horizontal travel. Require a
    # flat, straight approach and reject all ambiguous or hazardous ends.
    hard=(2,4,5,6,9)
    if t.block(a+dx,y,b+dz) not in hard:return False
    if t.block(a+dx,y+1,b+dz) not in hard:
        if narrow or not allow_step or not t.stand(a+dx,y+1,b+dz):return False
        if t.block(a+2*dx,y,b+2*dz) not in hard or not t.stand(a+2*dx,y+1,b+2*dz):return False
        if t.block(a,y+2,b)!=1:return False
    if encounter(t,s,offset,2.3) or lava_contact(t,s,offset,2.3):return False
    return True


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


def _settled(e,s):
    last = getattr(e,'at_start',None)
    return bool(last and e.still>=4 and all(abs(last[k]-s[k])<.001 for k in 'xyz'))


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
        shelf=shelf_stop(t,s,offset,allow_step=True,settled=_settled(e,s))
        if not shelf and not _dry_exit(t,s,offset):continue
        x,z=project(s,offset,1.0 if shelf else 1.7)
        if e.guard.risk((x,z),now):continue
        heading=s['yaw']+offset
        turn=e._turn_towards(s,heading)
        e.step_note.update(rim_support=t.rim,rim_heading=heading)
        if turn:
            e.rim_heading=(t.origin,heading,until)
            return e.note('边缘脱困','脚下仅有边角支撑，转向验证过的平地',turn)
        e.step_note['rim_exit']=True
        if shelf:
            e.step_note['rim_shelf']=True
            return e.note('边缘脱困','沿已踩住的干地直走，遇实墙或安全台阶后复查','forward')
        return e.note('边缘脱困','整步都能踩到实地，步行离开边缘','forward')


def lava_contact(t,s,offset,length):
    """Collision sweep including the four corners, with a small drift margin."""
    if 8 not in t.grid:return
    y=t.origin[1]
    seen=set()
    for i in range(1,math.ceil(length/.12)+1):
        x,z=project(s,offset,min(length,.12*i))
        for a in range(math.floor(x-.36),math.floor(x+.36)+1):
            for b in range(math.floor(z-.36),math.floor(z+.36)+1):
                if (a,b) in seen:continue
                seen.add((a,b))
                if exposed(t,a,y,b)!='lava':continue
                # Allow movement away from a contact already at our heels.
                if math.hypot(x-a-.5,z-b-.5)>math.hypot(s['x']-a-.5,s['z']-b-.5)+.01:
                    continue
                return a,b


class LavaRetreat:
    """Turn away once, keep the heading through the turn and recheck each stride."""
    def __init__(self):
        self.target=None
        self.origin=None
        self.yaw=None
        self.until=0
        self.failed=set()
        self.hot=[]

    def recent(self,point,now):
        return any(expiry>now and math.dist(point,loc)<3.5 for loc,expiry in self.hot)

    def choose(self,e,s,p,proposal):
        t=e.terrain
        if not t or e.swimming or (e.shaft_depth(s) or 0)>.5:
            self.target=None
            return
        now=e.mem.ticks
        pos=xy(s)
        if self.target and (now>=self.until or math.dist(pos,self.origin)>=4.2):
            self.target=None
        if self.target is None:
            # Only visible surfaces trigger a U-turn. A buried seam is harmless.
            threats=[q for q,c in p.get('observed',{}).items() if c==8]
            if not threats and 8 in t.grid:
                fx,fz=project(s,0,1.)
                for (x,y,z),c in e.sight.around.items():
                    if c!=8:continue
                    dx,dz=x+.5-s['x'],z+.5-s['z']
                    if math.hypot(dx,dz)<=4 and dx*(fx-s['x'])+dz*(fz-s['z'])>0:
                        threats.append((x,y,z))
            if not threats:return
            self.target=min(((x+.5,z+.5) for x,y,z in threats),key=lambda q:math.dist(q,pos))
            self.origin=pos
            self.hot=[q for q in self.hot if q[1]>now][-6:]
            self.hot.extend([(pos,now+480),(self.target,now+480)])
            self.yaw=s['yaw']+180.
            self.until=now+112
            self.failed.clear()
            e.queue.clear()
            e.guard.exits.clear()
            e.escape_yaw=e.open_lane=e.lane=e.rim_heading=None
            e.step_note['lava_seen']=self.target
        if e.shaft_anchor and (e.shaft_depth(s) or 0)<=.5:
            e.shaft_anchor=None
            e.committed=False
        if e.blocked and e.mem.last_macro in ('forward','forward_jump'):
            self.failed.add(round(s['yaw']/15)%24)
        # Retracing the approach is deliberate. It must not trigger the
        # generic circuit detector's route back to the hazardous junction.
        e.guard.exits.branches.stop()
        e.exit_origin=e.exit_goal=e.exit_heading=None
        e.next_exit=max(e.next_exit,e.walked+10)
        e.track.steps.clear()
        e.queue.clear()
        e.escape_yaw=e.open_lane=None
        closest=math.dist(pos,self.target)
        e.step_note.update(lava_escape=self.target)
        for correction in [0]+[a for n in range(15,181,15) for a in (n,-n)]:
            yaw=self.yaw+correction
            if round(yaw/15)%24 in self.failed:continue
            d=yaw-s['yaw']
            end=project(s,d,1.55)
            if math.dist(end,self.target)<closest+.12:continue
            cells,problem=t.straight(s,yaw,2.15,e.guard.exits.fail)
            if not cells or problem or encounter(t,s,d,2.3):continue
            move='forward_jump' if any(cell[1]>t.start[1] for cell in cells) else 'forward'
            if stride_risk(t,dict(s,yaw=yaw),move):continue
            self.yaw=yaw
            e.step_note['lava_heading']=yaw
            turn=e._turn_towards(s,yaw)
            if turn:return e.note('岩浆避险','发现裸露岩浆，朝安全退路掉头',turn)
            e.lane=yaw
            if (proposal=='sprint_jump' and abs(s['pitch'])<=22 and s['food']>=10
                    and e._runway(s,0)>=6.4 and not encounter(t,s,0,6.4)
                    and not stride_risk(t,s,'sprint_jump')
                    and not t.straight(s,s['yaw'],6.4,e.guard.exits.fail)[1]):
                move='sprint_jump'
            return e.note('远离岩浆','整步检查地面与身体两侧，离开熔岩边缘',move)
        # A wall may close the original retreat. Use the existing local exit planner.
        move=e.guard.exits.step(e,s,'defense',self.target)
        if move:return move
        return e.note('岩浆避险','没有可核实的安全落脚点，先制动','sneak')


def stride_risk(t,s,move):
    """Use the execution sweep when choosing mining stances, too."""
    jump=move in ('forward_jump','sprint_jump')
    length=6.4 if move=='sprint_jump' else 3.15 if jump else 2.3
    contact=lava_contact(t,s,180 if move=='back' else 0,length)
    if contact:return 'lava',contact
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
    return risk


def safe_motion(e,s,move):
    t=e.terrain
    if not t or move not in ('forward','forward_jump','sprint_jump','back'):
        return move
    if e.swimming:
        # Let air rescue control the stroke, but don't swim onto a lava bank.
        length=6.4 if move=='sprint_jump' else 3.15 if move=='forward_jump' else 2.3
        hit=lava_contact(t,s,180 if move=='back' else 0,length)
        if not hit:return move
        e.step_note.update(veto_risk=('lava',hit),avoid_macro=move)
        e.cross_yaw=e.cross_goal=None
        return e.note('水中避险','上岸方向有岩浆，换向重新检查','turn_right_big')
    # The body can still be supported for the first fraction of a step
    # even as its centre crosses another empty column at a corner.
    if (move in ('forward','back') and t.rim and exposed(t,*t.origin)=='drop'
            and (_dry_exit(t,s,180 if move=='back' else 0)
                 or (move=='forward' and e.step_note.get('rim_shelf') and shelf_stop(t,s,0,allow_step=True,settled=_settled(e,s))))):
        e.step_note.update(rim_exit=True,rim_support=t.rim)
        return move
    risk=stride_risk(t,s,move)
    if not risk:return move
    if (risk==('drop',(t.origin[0],t.origin[2])) and t.rim
            and e.step_note.get('tree_move')==move):
        from mc_rl.canopy import check_path
        if check_path(t,s,0,move=='forward_jump')==e.step_note.get('tree_landing'):
            e.step_note['rim_exit']=True
            return move
    if risk==('drop',(t.origin[0],t.origin[2])) and t.rim:
        escape=rim_departure(e,s)
        if escape:return escape
    e.step_note.update(veto_risk=risk,avoid_macro=move)
    # Discard the approach that requested the unsafe stride. Marking just
    # the edge is insufficient because _bore would immediately face it again.
    if (e.wall and e.wall.stage=='approach' and e.route_phase=='锁定石壁'
            and move in ('forward','forward_jump')):
        e._finish_mine(s,'入口直行落点危险')
    e.queue.clear()
    e.guard.exits.pending=None
    e.field.site_heading=None
    e.field.site_attempt=None
    e.open_lane=None
    e.lane=None
    if e.cross_yaw is not None and move!='back':
        e.failed_bearings.append(e.cross_yaw)
        e.cross_yaw=e.cross_goal=None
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


def roof_face(s,offset=0):
    # seal_above rotates another +90 degrees and aims 70 degrees up.
    a=math.radians(s['yaw']+offset+90)
    sides=[]
    for key,v in (('x',-math.sin(a)),('z',math.cos(a))):
        if abs(v)<1e-6:continue
        gap=(1-s[key]%1 if v>0 else s[key]%1)/abs(v)
        side=(int(math.copysign(1,v)),0) if key=='x' else (0,int(math.copysign(1,v)))
        sides.append((gap,side))
    gap,side=min(sides)
    return side,1.54+gap*math.tan(math.radians(70))


def roof_action(e,s,depth):
    # Check which wall the existing macro will actually hit from this pose.
    # An oblique ray can go over the lip of a three-block shaft.
    if e.terrain is None:
        return e.note('封顶','尝试放置后检查库存与遮天','seal_above')
    t=e.terrain
    x,y,z=t.origin
    options=[]
    for d in range(-165,181,15):
        (dx,dz),height=roof_face(s,d)
        if (dx,dz) in e.roof_misses:continue
        if not 2.05<=height<4.0:continue
        h=math.floor(height)
        if t.block(x+dx,y+h,z+dz) not in SOLID:continue
        if any(t.block(x,y+j,z)!=1 for j in range(2,h+1)):continue
        # Prefer a solid face at head+1, away from the upper edge.
        options.append((h, height>=2.97, abs(d), abs(2.75-height),d,dx,dz,height))
    if options and e.roof_turns<6:
        h,_,_,_,d,dx,dz,height=min(options)
        e.step_note.update(roof_face=(dx,h,dz),roof_height=round(height,3),roof_turn=d)
        turn=e._turn_towards(s,s['yaw']+d)
        if turn:
            e.roof_turns+=1
            return e.note('封顶对准','预留封顶动作自带的右转，瞄准有支撑的井壁',turn)
        return e.note('封顶','对准未失败的井壁，放置后复核材料和遮天','seal_above')
    if not e.roof_misses and not e.roof_turns and (s['life']<=10 or depth<3):
        return e.note('封顶','浅井内先尝试紧急封顶，复核实际消耗','seal_above')
    return None


class ShaftLight:
    """Settle after placement and reject a torch immediately picked back up."""
    def __init__(self):
        self.pending=None
        self.failed=[]
        self.confirmed=False
        self.align=0
        self.craft_misses=0

    def observe(self,e,s):
        if e.mem.last_macro=='craft_torch' and e.prev and e.prev['sealed']:
            self.craft_misses=0 if s['torch']>e.prev['torch'] else self.craft_misses+1
            e.step_note['shaft_craft_result']='已制成' if not self.craft_misses else '未增加'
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
        elif e.task.name=='torch' and not s['sealed']:
            # Daylight makes brightness an unreliable check outdoors.
            if age<24:return
            self.confirmed=True
            e.step_note['light_result']='专项放置后库存未回升'
        elif age<80:return
        elif before and bright and bright[0]<before[0]+10 and s['light']<=1:
            self.failed.append(aim)
            e.step_note['light_result']='亮度未上升'
        else:
            self.confirmed=True
            e.step_note['light_result']='库存稳定并复核照明'
        self.pending=None

    def place_outside(self,e,s):
        # The macro looks down 60 degrees. A close wall struck at eye level
        # can put the torch in mid-air. Aim for a dry floor or a low wall,
        # with a solid floor under the torch even on a side hit.
        t=e.terrain
        if not t:return e.note('照明','放置后复核库存','place_torch')
        if s['pitch'] < -59:
            return e.note('照明对准','从仰视回正，确保动作能向下瞄准','look_level')
        self.align+=1
        y=t.origin[1]
        choices=[]
        if abs(s['y']-y)<.025 and self.align<=10:
            for d in range(-165,181,15):
                yaw=s['yaw']+d
                if any(abs((yaw-h+180)%360-180)<40 for h in self.failed):continue
                # Check both sides of the head/feet boundary. Reject grazing
                # edges and unstable supports rather than risking an instant drop.
                for r in (.18,.36,.48,.6,.75,.93):
                    x,z=project(s,d,r)
                    a,b=math.floor(x),math.floor(z)
                    if t.block(a,y+1,b)!=1:break
                    if t.block(a,y,b)!=1:break
                    if r==.93 and t.block(a,y-1,b) in (2,4,5,9):
                        margin=min(x%1,1-x%1,z%1,1-z%1)
                        if margin>=.04:choices.append((abs(d),-margin,d))
        if choices:
            _,_,d=min(choices)
            turn=e._turn_towards(s,s['yaw']+d)
            if turn:return e.note('照明对准','避开贴脸墙面，瞄准有支撑的地面',turn)
            return e.note('照明','朝干燥的实心地面放置，下一步核对库存','place_torch')
        if (not choices and self.align<=10 and t.block(*t.origin)==1
                and t.block(t.origin[0],y-1,t.origin[2]) in (2,4,5,6,9)):
            # A narrow pit has no exposed adjacent floor. Reuse the shaft
            # placement geometry instead of aiming at the nearest upper wall.
            op=self.choose(e,s)
            if op:return op
        self.align=0
        self.failed.clear()
        return e.detour(s,'附近没有稳定的火把落点，换位后再检查')

    def choose(self,e,s):
        if self.confirmed:return
        if self.pending:return e.note('复核照明','等掉落物和光照更新，核对火把是否回包','sneak')
        if len(self.failed)>=3 or self.align>=12:return
        # Coal can be picked up on the last dig or even on the sealing step.
        # Stay under cover and recheck actual inventory before attempting placement.
        if not s['torch']:
            if s['coal']>=1 and s['stick']>=1 and self.craft_misses<2:
                e.step_note['shaft_craft_attempt']=self.craft_misses+1
                return e.note('井内制火把','封顶后煤和木棍齐备，合成后复核库存','craft_torch')
            return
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
