"""V20 world-cell tree lock and foliage checks, adapted to 15° aiming."""
import math
from collections import Counter
from mc_rl.macros import expand

EYE, REACH = 1.62, 4.


def wrap(a):
    return (a+180)%360-180


def target_angles(x,y,z):
    r = math.hypot(x,z)
    return math.degrees(math.atan2(-x,z)), math.degrees(math.atan2(EYE-y,max(.001,r))), r


def delta(s,goal):
    return tuple(v-s[k] for k,v in zip('xyz',goal))


def world(s,point):
    return tuple(s[k]+v for k,v in zip('xyz',point))


def face_cell(s,ray):
    r=ray['distance']+.02
    a,b=map(math.radians,(s['yaw'],s['pitch']))
    return (math.floor(s['x']-math.sin(a)*r*math.cos(b)),
            math.floor(s['y']+EYE-r*math.sin(b)),
            math.floor(s['z']+math.cos(a)*r*math.cos(b)))


class Grove:
    def __init__(self):
        self.lock=None
        self.avoid={}
        self.note={}
        self.now=0
        # A cluster can have many visible leaves. Never key a search by a
        # particular leaf. Real logs and grounded drops always take priority.
        self.finished=set()
        self.probes={}
        self.last_trunk=None

    def checked(self,cell):
        x,_,z=cell
        return any((x-a)**2+(z-b)**2<=16 for a,b in self.finished)

    def cluster(self,cell):
        x,_,z=cell
        for a,b in self.probes:
            if (x-a)**2+(z-b)**2<=16:
                return a,b
        self.probes[x,z]={'steps':0,'cuts':0}
        return x,z

    def finish(self,anchor,reason):
        self.finished.add(anchor)
        self.note.update(crown_done=anchor,crown_result=reason)
        if self.lock and self.lock[0]=='leaves' and self.checked(self.lock[1:]):
            self.lock=None


class WoodSkills:
    def reset_wood(self):
        self.grove=Grove()
        self.tree=self.tree_progress=self.leaf_face=self.view_hint=None
        self.leaf_aims=self.leaf_tries=0
        self.trunk_views=[]
        self.aim_history=[]
        self.view_until=0
        self.view_skip={}
        self.log_hits=Counter()
        self.pending_log=self.pickup=None
        self.pickup_until=self.pickup_cooldown=0
        self.branch_turns=0
        self.approach_once=None

    def _wood_goal(self, s, priv, logs):
        """Lock a world cell, not an index in the per-frame list. Leaves are only a hint."""
        from mc_rl.privileged import BLOCK_CODES
        n = self.grove
        key = n.lock if n.lock and n.lock[0] in ("log","leaves") else None
        old = key
        def distance(k):
            return math.dist((s["x"],s["y"]+EYE,s["z"]),tuple(v+.5 for v in k[1:]))

        def choose(kind, points):
            options = []
            for p in points:
                x,y,z = world(s,p)
                k = (kind,math.floor(x),math.floor(y),math.floor(z))
                if k in n.avoid or self.approach.excludes(s,k) or not -1.1 <= p[1] <= 5.5:
                    continue
                d = math.hypot(p[0],p[2])
                if kind == "leaves" and (d < .8 or p[1] < .1 or n.checked(k[1:])):
                    continue
                options.append((distance(k) if kind=="log" else d+.8*abs(p[1]-1),k))
            return min(options)[1] if options else None

        if key:
            observed = priv.get("observed",{}).get(key[1:])
            if self.approach.excludes(s,key) or (key[0]=="leaves" and n.checked(key[1:])):
                key=None
            elif key in n.avoid or (observed is not None and observed != BLOCK_CODES[key[0]]):
                n.note["release"] = "observed_change" if key not in n.avoid else "unreachable"
                key = None
        nearest = choose("log",logs)
        if nearest:
            if not key or key[0]=="leaves":
                key = nearest
            elif nearest != key and distance(nearest)+.6 < distance(key):
                # Ignore tiny changes as the camera moves between adjacent trunks.
                n.note.update(release="nearer_log", previous_tree=key[1:])
                key = nearest
        if not key:
            key = choose("leaves",priv.get("leaves",()))
        n.lock = key
        if not key:
            self.tree_progress = None
            self.target = None
            return None
        goal = tuple(v+.5 for v in key[1:])
        dx,dy,dz = delta(s,goal)
        dist = math.hypot(dx,dz)
        if old != key or not self.tree_progress:
            self.trunk_views.clear()
            self.tree_progress = (n.now,dist,n.now)
            self.lane = self.escape_yaw = None
        start,best,last = self.tree_progress
        if dist < best-.35:
            self.tree_progress = (start,dist,n.now)
        elif n.now-last > (320 if dist > 2 else 480):
            n.note["release"] = "no_approach"
            if dist>4 and self.terrain is not None and not self.landing:
                self.reject_entry(s,key,'no_approach')
                return None
            if key[0]=='leaves':n.finish(n.cluster(key[1:]),'树冠接近失败，先离开这片区域')
            n.avoid[key] = n.now+160
            n.lock = self.target = None
            return None
        visible = any(tuple(map(math.floor,world(s,p))) == key[1:]
                      for p in (logs if key[0]=="log" else priv.get("leaves",())))
        n.note.update(tree=goal,tree_kind=key[0],tree_age=n.now-start,
                      tree_source="visible" if visible else "memory")
        self.target = key[1:]
        return key,goal

    def _face_visible_log(self, s, priv, tree):
        """Prefer a visible part of the trunk over harvesting unrelated leaves."""
        key,goal = tree
        aim = priv.get("log_aim",{}).get(key[1:])
        if aim is None:
            aim = target_angles(*delta(s,goal))[:2]
        yaw,pitch = aim
        dx,dy = wrap(yaw-s["yaw"]), pitch-s["pitch"]
        self.grove.note["aim_angles"] = (yaw,pitch)
        if max(abs(dx),abs(dy)) < 2.6:
            # No finer camera step. A leaf really is in the selected line.
            return None
        if abs(dx) >= abs(dy):
            move = self._turn_towards(s,yaw)
        else:
            move = self._pitch_towards(s,pitch,9)
        if not move:
            return None
        # A visible sliver can fall between two attainable camera angles.
        # Test the macro endpoint against poses that still hit leaves here.
        dp,da = expand(move,s,1)[0]["camera"]
        xyz = tuple(s[k] for k in "xyz")
        self.trunk_views.append((xyz,s["yaw"],s["pitch"]))
        self.trunk_views = self.trunk_views[-8:]
        if any(math.dist(xyz,pos)<.15 and abs(wrap(s["yaw"]+da-a))<1
               and abs(s["pitch"]+dp-p)<1 for pos,a,p in self.trunk_views):
            self.grove.note["replan"] = "clear_aim_gap"
            return None
        return move

    def _leaf_in_way(self, s, face, *, aimed=False):
        """Only a blocked stride or an actual obstruction to a selected log."""
        n=self.grove
        x,y,z=face
        if y<math.floor(s["y"]):
            return None
        # A trunk seen through a narrow gap can sit between two reachable
        # camera angles. Do not clear the leaf if it is behind the trunk.
        goal=n.note.get("tree")
        if aimed and n.note.get("tree_kind")=="log" and goal:
            dx,dy,dz=delta(s,goal)
            length=math.hypot(dx,dy-EYE,dz)
            aim=n.note.get("aim_angles") or target_angles(dx,dy,dz)[:2]
            if (aim and length<=REACH+.5 and abs(wrap(aim[0]-s["yaw"]))<=9
                    and abs(aim[1]-s["pitch"])<=9):
                return "trunk"
        if y>math.floor(s["y"])+1 or abs(s["pitch"])>50:
            return None
        # The camera may just be panning past foliage at the side. Test
        # against the intended short stride, not the full mining reach.
        yaw=s["yaw"]
        if goal and n.note.get("tree_kind")=="log":
            dx,_,dz=delta(s,goal)
            if math.hypot(dx,dz)<.5:
                return None
            yaw=target_angles(dx,0,dz)[0]
        a=math.radians(yaw)
        # A close face in the player's path is enough; farther leaves require
        # a failed forward move. Neither case counts an arbitrary ray hit.
        failed=s["stuck"] and self.mem.last_macro in ("forward","forward_jump","sprint_jump")
        reach=1.35 if failed else .78
        for step in range(1,9):
            d=step*reach/8
            u=s["x"]-d*math.sin(a)
            v=s["z"]+d*math.cos(a)
            if abs(u-x-.5)<.77 and abs(v-z-.5)<.77:
                return "blocked_stride" if failed else "near_path"
        return None

    def _clear_leaves(self, s, priv, *, gathering=False):
        """Keep leaves as hints. Only cut a confirmed obstruction."""
        ray=priv.get("ray") or {}
        n=self.grove
        if not s["stuck"]:
            self.leaf_aims=0
        dist=ray.get("distance",math.inf)
        if ray.get("hit")=="block" and ray.get("type") in ("leaves","leaves2"):
            if not 0<dist<=REACH:
                return None
            yaw,pitch=map(math.radians,(s["yaw"],s["pitch"]))
            along=(dist+.02)*math.cos(pitch)
            face=(math.floor(s["x"]-math.sin(yaw)*along),
                  math.floor(s["y"]+EYE-math.sin(pitch)*(dist+.02)),
                  math.floor(s["z"]+math.cos(yaw)*along))
            goal=n.note.get("tree")
            aimed=bool(goal and n.note.get("tree_kind")=="log" and
                       dist<math.dist((s["x"],s["y"]+EYE,s["z"]),goal))
            why=self._leaf_in_way(s,face,aimed=aimed)
            if not why:
                return None
            if face!=self.leaf_face or self.mem.last_macro!="chop":
                self.leaf_face,self.leaf_tries=face,0
            self.leaf_aims=0
            if self.leaf_tries>=2:
                return None
            self.leaf_tries+=1
            n.note.update(clear_leaf=face,leaf_attempt=self.leaf_tries,leaf_reason=why)
            return "chop"

        # No centre hit: only deliberately aim at foliage after a failed
        # forward stride, never just because two leaf blocks are visible.
        if (not gathering or self.leaf_aims>=2 or not s["stuck"]
                or self.mem.last_macro not in ("forward","forward_jump","sprint_jump")
                or ray.get("type") in ("log","log2")
                or (n.note.get("tree_kind")=="log" and n.note.get("tree_source")=="visible")):
            return None
        close=[]
        for dx,dy,dz in priv.get("leaves",()):
            face=tuple(map(math.floor,world(s,(dx,dy,dz))))
            if not self._leaf_in_way(s,face):
                continue
            yaw,pitch,h=target_angles(dx,dy,dz)
            angle=abs(wrap(yaw-s["yaw"]))
            if .3<h<=1.85 and abs(dy-EYE)<=.8 and angle<=35:
                close.append((angle+abs(pitch-s["pitch"]),yaw,pitch))
        if close:
            _,yaw,pitch=min(close)
            aim=self._turn_towards(s,yaw) or self._pitch_towards(s,pitch)
            if aim:
                self.leaf_aims+=1
                n.note.update(replan="aim_leaves",leaf_reason="blocked_stride")
                return aim
        return None

    def wood_result(self,s,p):
        """Only an executed strike on the same surviving cell is a failed chop."""
        n=self.grove
        n.note={}
        n.now=self.mem.ticks
        n.avoid={k:t for k,t in n.avoid.items() if t>n.now}
        # A pickup can happen several decisions after the chop. Remember the
        # trunk column, not the moving player. Only inventory confirms a gain.
        if self.pending_log is not None and self.mem.last_macro=='chop':
            n.last_trunk=(self.pending_log,n.now)
        if not self.prev_no_gain and n.last_trunk:
            cell,when=n.last_trunk
            if n.now-when<=240 and math.hypot(s['x']-cell[0]-.5,s['z']-cell[2]-.5)<=5:
                n.finish((cell[0],cell[2]),'原木已入包，忽略同一区域的纯树叶线索')
                self.view_hint=None
            n.last_trunk=None
        if self.pending_log is None:
            return
        cell=self.pending_log
        self.pending_log=None
        if self.mem.last_macro!='chop':
            return
        ray=p.get('ray') or {}
        same=ray.get('type')=='log' and face_cell(s,ray)==cell
        present=p.get('observed',{}).get(cell)
        if same or present==2:
            self.log_hits[cell]+=1
        else:
            self.log_hits.pop(cell,None)
            if n.lock==('log',*cell):
                n.lock=self.tree=self.tree_progress=None
            if present is not None and self.prev_no_gain:
                self.pickup=(cell[0]+.5,s['y'],cell[2]+.5)
                self.pickup_until=n.now+64
        if self.prev_no_gain and self.pickup_until<n.now:
            self.pickup_until=n.now+64

    def recent_drop(self,s,p,*,allow_visible=False):
        """Prefer a visible dropped item. A missing target only warrants a short check."""
        now=self.mem.ticks
        visible=[e for e in p.get('entities',()) if e['name'] in ('log','log2')
                 and abs(e['dy'])<=1.6 and math.hypot(e['dx'],e['dz'])<=4]
        if now<self.pickup_cooldown or (now>=self.pickup_until and not (allow_visible and visible)):
            self.pickup=None
            return
        if visible:
            obj=min(visible,key=lambda e:math.hypot(e['dx'],e['dz']))
            self.pickup=world(s,(obj['dx'],obj['dy'],obj['dz']))
        if not self.pickup:
            return
        yaw,_,dist=target_angles(*delta(s,self.pickup))
        if dist<(.3 if visible else .92) or self.blocked>=2:
            self.pickup=None
            self.pickup_cooldown=now+24
            return
        if dist>4.2:return
        turn=self._turn_towards(s,yaw)
        if turn:
            return self.note('拾取原木','转向已见掉落物或刚砍下的树干位置',turn)
        if self.hazard(s) or (self.grid is not None and self._wet_ahead(s)):
            self.pickup=None
            self.pickup_cooldown=now+64
            return
        return self.walk(s,p,'拾取原木','走近原木掉落物' if visible else '原木方块已消失，靠近原位置复查背包')

    def survey_tree(self,s,p,*,support=()):
        """Use a peripheral cue only to aim. Do not navigate until seen in front."""
        n=self.grove
        now=n.now
        if self.view_hint is not None and (now>=self.view_until or
                (n.checked(self.view_hint) and self.sight.around.get(self.view_hint)!=2)):
            self.view_skip[self.view_hint]=now+160
            self.view_hint=None
        options=[]
        for k,c in self.sight.around.items():
            if c not in (2,3) or k in support or self.view_skip.get(k,0)>now:continue
            kind='log' if c==2 else 'leaves'
            if self.approach.excludes(s,(kind,*k)):continue
            if (kind,*k) in n.avoid or k in p.get('observed',{}):continue
            if kind=='leaves' and (n.checked(k) or n.lock or any(
                    not n.checked(pos) and code==3 and not self.approach.excludes(s,('leaves',*pos))
                    for pos,code in p.get('observed',{}).items())):continue
            pos=tuple(v+.5 for v in k)
            x,y,z=delta(s,pos)
            yaw,pitch,r=target_angles(x,y,z)
            if not -1.1<=y<=5.5 or r<.65:continue
            options.append((c,k!=self.view_hint,r+(abs(wrap(yaw-s['yaw']))+abs(pitch-s['pitch']))/45,k))
        if options:
            k=min(options)[-1]
            if k!=self.view_hint:
                self.view_hint=k
                self.view_until=now+80
        if self.view_hint is not None:
            k=self.view_hint
            yaw,pitch,r=target_angles(*delta(s,tuple(v+.5 for v in k)))
            aim=self._turn_towards(s,yaw) or self._pitch_towards(s,pitch,8)
            if aim:
                return self.note('找树','记住侧面线索，转头核对树干或树冠',aim)
            self.view_skip[k]=now+160
            self.view_hint=None

    def inspect_canopy(self,s,p,key,goal):
        """Open a view through the near face, then look for a trunk again."""
        n=self.grove
        anchor=n.cluster(key[1:])
        budget=n.probes[anchor]
        yaw,pitch,dist=target_angles(*delta(s,goal))
        n.note.update(crown=anchor,probe=budget['steps'],openings=budget['cuts'])
        # Approach first, without standing under a succession of different leaves.
        ray=p.get('ray') or {}
        can_reach=(ray.get('hit')=='block' and ray.get('type') in ('leaves','leaves2')
                   and 0<ray.get('distance',0)<=REACH and abs(wrap(yaw-s['yaw']))<=22)
        if (dist>2.8 and not can_reach and self.blocked<2
                and budget['steps']<7 and budget['cuts']<3):
            turn=self._turn_towards(s,yaw)
            if turn:return self.note('靠近树冠','向已确认的树冠靠近，寻找下方树干',turn)
            return self.walk(s,p,'靠近树冠','树叶提示附近有树，优先靠近下沿')
        budget['steps']+=1
        if budget['steps']<=7 and budget['cuts']<3:
            if (ray.get('type') in ('leaves','leaves2') and ray.get('hit')=='block'
                    and 0<ray['distance']<=REACH):
                face=face_cell(s,ray)
                # Do not dig down into the leaf we stand on or sweep unrelated sides.
                if (face[1]>=math.floor(s['y']) and not n.checked(face)
                        and math.hypot(face[0]-anchor[0],face[2]-anchor[1])<=4
                        and (abs(wrap(yaw-s['yaw']))<=22 or face==key[1:])):
                    if self.leaf_face!=face:
                        self.leaf_face,self.leaf_tries=face,0
                    if self.leaf_tries<2:
                        self.leaf_tries+=1
                        budget['cuts']+=1
                        n.note.update(clear_leaf=face,leaf_reason='open_view',
                                      openings=budget['cuts'])
                        return self.note('树冠开口','清掉树冠近侧叶片，下次观测先找露出的树干','chop')
            turn=self._turn_towards(s,yaw)
            if turn:return self.note('树冠对准','对准树冠下沿，避免原地环视',turn)
            aim=self._pitch_towards(s,pitch,9)
            if aim and abs(pitch)<=62:
                return self.note('树冠对准','上下调整到挡住视线的叶片',aim)
            if dist>1.7 and not self.blocked:
                return self.walk(s,p,'靠近树冠','再靠近一步核对树干')
        n.finish(anchor,'树冠已检查，寻找下一棵树')
        self.release_tree()
        self.view_hint=None
        self.lane=s['yaw']
        self.travel=0
        return self.teacher.travel(s) or self.explore_route(s,p,'找树')

    def release_tree(self):
        self.tree=self.grove.lock=self.tree_progress=None
        self.trunk_views.clear()
        self.branch_turns=0

    def trunk_pose(self,s,p,key,feet):
        """Test the *first* surface hit by reachable 15 degree macro endpoints.
        The ray grid contains only seen cells and short-term surface memory.
        No new trunk can be discovered from a hypothetical pose.
        """
        import numpy as np
        from mc_rl.teacher_sight import cast
        from mc_rl.privileged import grid_index
        cell=key[1:]
        eye=np.array(feet)+[0,EYE,0]
        origin=np.floor([s[k] for k in 'xyz']).astype(int)
        offset=np.array(cell)+.5-eye
        if np.linalg.norm(offset)>REACH+.87:
            return None
        yaw=math.degrees(math.atan2(-offset[0],offset[2]))
        pitch=math.degrees(math.atan2(-offset[1],math.hypot(offset[0],offset[2])))
        # Same yaw/pitch lattice at the end of a turn, including after a stride.
        a=s['yaw']+round(wrap(yaw-s['yaw'])/15)*15
        b=s['pitch']+round((pitch-s['pitch'])/15)*15
        poses=[(a+i,b+j) for i in (0,15,-15) for j in (0,15,-15)
               if abs(b+j)<=90]
        az,el=np.radians(poses).T
        dirs=np.stack((-np.sin(az)*np.cos(el),-np.sin(el),np.cos(az)*np.cos(el)),1)
        hits=np.full(len(poses),-1,dtype=int)
        cast(p['grid'],eye-origin,dirs,np.full(len(poses),REACH),hits=hits)
        target=grid_index(*(np.array(cell)-origin))
        valid=[pose for pose,hit in zip(poses,hits) if hit==target]
        return min(valid,key=lambda q:abs(wrap(q[0]-yaw))+abs(q[1]-pitch),default=None)

    def wood_stance(self,s,p,key,goal):
        if p.get('grid') is None or self.landing is not None:
            return
        feet=(s['x'],s['y'],s['z'])
        if math.dist(goal,(s['x'],s['y']+EYE,s['z']))>5.25:
            return
        current=self.trunk_pose(s,p,key,feet)
        if current:
            # Actual crosshair authorization remains in wood_route.
            turn=self._turn_towards(s,current[0]) or self._pitch_towards(s,current[1],8)
            if turn and self.looks<5:
                self.grove.note['standing_aim']=current
                return self.note('对准树干','原地有可触及的树干表面，转到可用准星角度',turn)
            if not turn and not self.blocked:
                return
        if self.branch_turns>=2:
            return
        for cost,d,end in sorted(self.goal_strides(s,goal)):
            if cost>5.6 or (not d and self.blocked):
                continue
            pose=self.trunk_pose(s,p,key,end)
            if not pose:
                continue
            self.grove.note.update(stance=end,stance_aim=pose)
            self.branch_turns+=1
            if d:
                return self.commit_stride(s,d,end,'选择能看见树干表面的侧面站位，迈步前复核')
            return self.walk(s,p,'接近树干','向前一步可瞄到树干，移动后重新核对')

    def reject_entry(self,s,key,why):
        self.approach.reject(s,key,self.mem.ticks,why)
        self.grove.note.update(release=why,failed_entry=key)
        self.release_tree()
        self.view_hint=self.target=self.escape_yaw=self.exit_heading=self.exit_goal=None
        self.queue.clear()
        self.exit_origin=(s['x'],s['z'])
        self.exit_until=self.mem.ticks+160
        self.exit_note='多次尝试接近仍未缩短距离，暂时避开同侧入口'

    def wood_route(self,s,p,*,local_only=False):
        """For the day plan return None rather than roaming after the last local cue."""
        n=self.grove
        ray=p.get('ray') or {}
        logs=p.get('logs',[])
        support=set()
        if self.terrain:
            # Single lessons must also preserve the block supporting our feet.
            support={(x,y-1,z) for x,y,z in [self.terrain.origin,*self.terrain.rim]}
            if ray.get('type')=='log' and face_cell(s,ray) in support:
                ray={}
            logs=[v for v in logs if tuple(map(math.floor,world(s,v))) not in support]
            if n.lock and n.lock[1:] in support:self.release_tree()
            if self.view_hint in support:self.view_hint=None
        # A log at contact can block the last metre to a dropped item.
        # Cut the actual obstacle before attempting to walk through it.
        contact=ray.get('type')=='log' and 0<ray.get('distance',99)<=1.35
        if not contact:
            if (self.pickup and self.escape_yaw is not None and self.escape_origin
                    and n.now<self.pickup_until and self.mem.decisions<self.escape_until
                    and math.dist((s['x'],s['z']),self.escape_origin)<.35):
                step=self.relocate(s,'绕障','先试走选定的绕障方向，再复查原木掉落位置')
                if step:return step
            drop=self.recent_drop(s,p,allow_visible=True)
            if drop:return drop
        if ray.get('type')=='log' and ray['distance']<=REACH:
            cell=face_cell(s,ray)
            if self.log_hits[cell]<6:
                self.approach.exit=None
                self.pending_log=cell
                n.lock=('log',*cell)
                self.tree=tuple(v+.5 for v in cell)
                self.tree_progress=None
                self.view_hint=None
                self.branch_turns=0
                return self.note('采木','准星确认可触及原木，按方块分别复查挥击结果','chop')
            n.avoid[('log',*cell)]=n.now+160
            self.log_hits.pop(cell,None)
            self.release_tree()
            return self.detour(s,'同一个原木方块连续挥击未改变，换位复核')
        if self.terrain and not self.landing and self.approach.stalled(s,n.lock,self.loop_event):
            self.reject_entry(s,n.lock,'approach_loop')
        if self.approach.exit:
            if any(math.dist((dx,dy-EYE,dz),(0,0,0))<=REACH for dx,dy,dz in logs):
                self.approach.exit=None
            else:
                self.approach.note['leaving']=True
                return self.leave_loop(s) or self._break_isolation(s)
        if not logs and (not n.lock or n.lock[0]=='leaves'):
            turn=self.survey_tree(s,p,support=support)
            if turn:return turn
        elif logs:
            self.view_hint=None
        old=n.lock
        tree=self._wood_goal(s,p,logs)
        self.tree=tree[1] if tree else None
        if not tree and local_only:
            self.step_note['wood_local_empty']=True
            return None
        if not tree:
            if self.approach.exit:
                return self.leave_loop(s) or self._break_isolation(s)
            if abs(s['pitch'])>35 and self.looks<3:
                return self.note('找树','恢复前方视野再找树干','look_level')
            return self.teacher.travel(s) or self.explore_route(s,p,'找树')
        key,goal=tree
        self.step_goal=goal
        if key!=old:self.branch_turns=0
        if (self.escape_yaw is not None and self.escape_origin and self.landing is None
                and math.dist((s['x'],s['z']),self.escape_origin)>=.35):
            self.escape_yaw=None
        if self.escape_yaw is not None and self.mem.decisions<self.escape_until and key==old:
            move=self.relocate(s,'绕障','保留树木坐标，先横向绕开障碍再接近')
            if move:return move
        # A ray can alternate between leaves and empty sky while aiming at
        # the same log. Track real camera poses across both targeting paths.
        pos=tuple(s[k] for k in 'xyz')
        if (old!=key or key[0]!='log' or not (self.mem.last_macro or "").startswith(('turn_', 'look_'))
                or (self.aim_history and math.dist(pos,self.aim_history[-1][0])>.15)):
            self.trunk_views.clear()
            self.aim_history.clear()
        visible=key[0]=='log' and n.note.get('tree_source')=='visible'
        if key[0]=='log':
            yaw,_,distance=target_angles(*delta(s,goal))
            pose=(round(s['yaw'])%360,round(s['pitch']))
            self.aim_history=(self.aim_history+[(pos,pose)])[-5:]
            poses=[p0 for _,p0 in self.aim_history]
            cycle=len(poses)==5 and poses[:3]==poses[2:]
            if cycle:
                n.note['replan']='camera_cycle'
                self.aim_history.clear()
                clear=self._clear_leaves(s,p,gathering=True)
                if clear:return self.note('清障','瞄准往返，清理已确认的阻挡',clear)
                if distance>1.2 and abs(wrap(yaw-s['yaw']))<=30 and not self.blocked:
                    return self.walk(s,p,'接近树干','交替瞄准仍未命中，先换站位')
                return self.detour(s,'瞄准往返，换侧面站位')
            # Don't aim at a tiny gap before a hit is possible. Keep the
            # existing checked stance search for the last reachable stride.
            if distance>REACH+.5:
                if abs(wrap(yaw-s['yaw']))>15:
                    return self.note('接近树干','先转向远处树干的大致方向',self._turn_towards(s,yaw))
                clear=self._clear_leaves(s,p,gathering=True)
                if clear:return self.note('清障','清除近处挡路的树叶',clear)
                return self.walk(s,p,'接近树干','远处树干先靠近，进入可触及范围再精瞄')
        # After leveling for a step, let a checked approach actually happen.
        # Discard the intent if another action or a different goal intervened.
        if (self.approach_once==(key,self.mem.decisions) and self.mem.last_macro=='look_level'
                and abs(s['pitch'])<=10 and not self.blocked):
            self.approach_once=None
            return self.walk(s,p,'接近树干','回正后复核通道，先移动再调整伐木视角')
        if visible and ray.get('type')=='leaves':
            aim=self._face_visible_log(s,p,tree)
            if aim:return self.note('对准树干','优先瞄准树叶缝隙中的树干',aim)
        if key[0]=='leaves':
            return self.inspect_canopy(s,p,key,goal)
        if visible and (ray.get('type') not in ('leaves','leaves2')
                        or self.grove.note.get('replan')=='clear_aim_gap'):
            stance=self.wood_stance(s,p,key,goal)
            if stance:return stance
        if not visible or ray.get('type')=='leaves':
            clear=self._clear_leaves(s,p,gathering=True)
            if clear:return self.note('清障','只移除挡住通道或已选树干的树叶',clear)
        x,y,z=delta(s,goal)
        yaw,pitch,dist=target_angles(x,y,z)
        near=math.hypot(dist,y-EYE)<=3.55
        if near:yaw,pitch=p.get('log_aim',{}).get(key[1:],(yaw,pitch))
        turn=self._turn_towards(s,yaw) if dist>.25 else None
        if turn:
            return self.note('对准树干','转向记住的树干位置',turn)
        if near or (visible and dist<1.8):
            look=self._pitch_towards(s,pitch,8.)
            if look:return self.note('对准树干','调整俯仰角对准可见原木',look)
        if self.blocked>=2 or self.looks>=6:
            self.branch_turns+=1
            if self.branch_turns>=3:
                n.avoid[key]=n.now+160
                self.release_tree()
            return self.detour(s,'保留树木位置，换侧面接近')
        move=self.walk(s,p,'接近树干','向已确认的树干前进，途中复查遮挡')
        if move=='look_level' and self.route_phase=='接近树干':
            self.approach_once=(key,self.mem.decisions+1)
        return move

