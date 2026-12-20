"""Teacher-only visual-first target acquisition and explicit voxel visibility checks."""
import math

import numpy as np

EYE=1.62
IMAGE_SIZE=128
# This course installation uses options.txt fov=1.5 -> 130 degrees, not default 70.
# Two pixels is a provisional information threshold, not a trained-model accuracy claim.
FOV_DEGREES=130.
MIN_TRUNK_WIDTH_PIXELS=2.
VISIBILITY_RADIUS=14
PASSABLE=(1,10)  # Air and non-solid vines. Vines are not support blocks.


def wrap(angle):return (angle+180.)%360.-180.


def projected_trunk_width(distance,fov=FOV_DEGREES):
    return IMAGE_SIZE/(2.*math.tan(math.radians(fov)/2.))/max(distance,.01)


def grid_geometry(priv):
    from mc_rl.privileged import GRID_MIN,GRID_SHAPE
    lo=tuple(priv.get('grid_min',GRID_MIN));shape=tuple(priv.get('grid_shape',GRID_SHAPE))
    grid=np.asarray(priv.get('grid',[])).reshape(-1)
    if grid.size!=int(np.prod(shape)):return None
    return grid.reshape(shape[1],shape[2],shape[0]),lo,shape


def voxel_code(geometry,cell):
    cells,lo,shape=geometry
    indices=[cell[i]-lo[i] for i in range(3)]
    if any(not 0<=indices[i]<shape[i] for i in range(3)):return None
    return int(cells[indices[1],indices[2],indices[0]])


def direction_from_angles(yaw,pitch):
    y,p=math.radians(yaw),math.radians(pitch)
    return np.asarray((-math.sin(y)*math.cos(p),-math.sin(p),math.cos(y)*math.cos(p)),float)


def cast_grid(state,priv,direction=None,max_distance=32.):
    geometry=grid_geometry(priv)
    if geometry is None:return dict(kind='unknown',reason='missing_grid')
    offset=np.asarray(priv.get('grid_offset',tuple(math.floor(state[k])-state[k] for k in ('x','y','z'))),float)
    origin=-offset+np.asarray((0.,EYE,0.))
    direction=direction_from_angles(state['yaw'],state['pitch']) if direction is None else np.asarray(direction,float)
    norm=float(np.linalg.norm(direction))
    if norm<1e-9:return dict(kind='unknown',reason='zero_direction')
    direction=direction/norm;cell=np.floor(origin).astype(int)
    step=np.sign(direction).astype(int)
    delta=np.full(3,np.inf);next_t=np.full(3,np.inf)
    for axis in range(3):
        if abs(direction[axis])>1e-10:
            delta[axis]=abs(1./direction[axis])
            boundary=cell[axis]+(1 if step[axis]>0 else 0)
            next_t[axis]=max(0.,(boundary-origin[axis])/direction[axis])
    distance=0.
    for _ in range(512):
        code=voxel_code(geometry,cell)
        if code is None:return dict(kind='unknown',reason='outside_grid',distance=distance)
        if code not in PASSABLE:
            world=tuple(int(round(state[k]+offset[i]))+int(cell[i]) for i,k in enumerate(('x','y','z')))
            relative=cell.astype(float)+.5+offset
            return dict(kind='block',code=code,cell=tuple(int(x) for x in cell),world=world,
                relative=relative.tolist(),point=[world[i]+.5 for i in range(3)],distance=float(distance),
                horizontal_distance=float(distance*math.hypot(direction[0],direction[2])))
        axis=int(next_t.argmin());distance=float(next_t[axis])
        if distance>max_distance:return dict(kind='none',distance=max_distance)
        cell[axis]+=step[axis];next_t[axis]+=delta[axis]
    return dict(kind='unknown',reason='ray_limit')


def crosshair_tree(state,priv,radius=VISIBILITY_RADIUS):
    hit=cast_grid(state,priv,max_distance=math.hypot(radius,24.))
    if hit.get('kind')!='block' or hit.get('code')!=2:return None
    if math.hypot(hit['relative'][0],hit['relative'][2])>radius:return None
    if projected_trunk_width(hit['distance'])<MIN_TRUNK_WIDTH_PIXELS:return None
    native=priv.get('ray')
    if native and native.get('distance',math.inf)<hit['distance']-.4:
        if native.get('hit')!='block' or native.get('type') not in ('log','log2'):return None
    return hit


def sight_to_point(state,priv,point,allowed_column=None):
    origin=np.asarray((state['x'],state['y']+EYE,state['z']),float)
    direction=np.asarray(point,float)-origin;distance=float(np.linalg.norm(direction))
    hit=cast_grid(state,priv,direction,max_distance=distance+.05)
    if hit['kind']=='none':return True,hit
    if hit['kind']=='block' and hit.get('code')==2 and allowed_column is not None:
        if (hit['world'][0],hit['world'][2])==tuple(allowed_column):return True,hit
    return False,hit


def direct_corridor(state,priv,point,stop_distance=2.,dry_land=False):
    """Conservative straight walking corridor: no wall, water, lava or large drop."""
    geometry=grid_geometry(priv)
    if geometry is None:return dict(clear=False,reason='missing_grid')
    dx,dz=point[0]-state['x'],point[2]-state['z'];distance=math.hypot(dx,dz)
    if distance<=stop_distance:return dict(clear=True,jump=False)
    height=int(math.floor(state['y']))
    offset=priv.get('grid_offset',tuple(math.floor(state[k])-state[k] for k in ('x','y','z')))
    origin_floor=[int(round(state[k]+offset[i])) for i,k in enumerate(('x','y','z'))]
    first_jump=False
    travel_end=distance-stop_distance
    # Include the endpoint without overshooting short approach/pickup paths.
    for travel in np.linspace(0.,travel_end,int(math.ceil(travel_end/.2))+1)[1:]:
        x=int(math.floor(state['x']+dx/distance*travel));z=int(math.floor(state['z']+dz/distance*travel))
        chosen=None
        for y in (height,height+1,height-1):
            # Collision/support both use the 0.6-wide body. At a step edge the
            # player may be supported by a side of its body before its centre.
            body_clear=True;supports=[]
            center_x=state['x']+dx/distance*travel
            center_z=state['z']+dz/distance*travel
            for side_x in (-.299,.299):
                for side_z in (-.299,.299):
                    bx=math.floor(center_x+side_x)-origin_floor[0]
                    bz=math.floor(center_z+side_z)-origin_floor[2]
                    supports.append(voxel_code(geometry,(bx,y-origin_floor[1]-1,bz)))
                    if any(voxel_code(geometry,(bx,yy-origin_floor[1],bz)) not in PASSABLE for yy in (y,y+1)):
                        body_clear=False
            if dry_land and any(code in (None,7,8) for code in supports):
                continue
            if body_clear and any(code is not None and code not in (1,7,8,10) for code in supports):
                chosen=y;break
        if chosen is None:return dict(clear=False,reason='wall_water_drop_or_headroom',at=[x,height,z])
        if travel<2.2 and chosen>height:first_jump=True
        height=chosen
    return dict(clear=True,jump=first_jump,end_height=height)


def land_corridor(state,priv,yaw,length):
    dx,_,dz=direction_from_angles(yaw,0.)
    point=(state['x']+dx*length,state['y'],state['z']+dz*length)
    return direct_corridor(state,priv,point,stop_distance=0.,dry_land=True)


def in_camera(state,relative):
    """Perspective projection onto the square student frame, including its corners."""
    x,y,z=relative
    y-=EYE
    yaw,pitch=map(math.radians,(state['yaw'],state['pitch']))
    right=x*math.cos(yaw)+z*math.sin(yaw)
    ahead=z*math.cos(yaw)-x*math.sin(yaw)
    depth=ahead*math.cos(pitch)-y*math.sin(pitch)
    up=y*math.cos(pitch)+ahead*math.sin(pitch)
    return depth>0 and max(abs(right),abs(up))<depth*math.tan(math.radians(FOV_DEGREES/2))


class VisibleTreePolicy:
    def __init__(self,radius=VISIBILITY_RADIUS,direction=1):
        if not 0<float(radius)<=VISIBILITY_RADIUS:raise ValueError('Visibility radius outside sensor bound')
        self.radius=float(radius);self.direction=1 if direction>=0 else -1
        self.phase='scan';self.target=None;self.column=None;self.blocked_columns=set()
        self.scan_degrees=0.;self.previous_scan_yaw=None;self.scan_band=0
        # Sweep the horizon, tilting only towards an actually exposed centre-stripe trunk.
        self.scan_pitches=(0.,)
        self.land_yaw=None
        self.land_position=None
        self.land_stalls=0
        self.failed_headings=[]
        self.resume_phase='scan'
        self.edge_correction=False
        self.jumping_to_tree=False
        self.finished=False
        self.pickup_until=0;self.last_log=None;self.last_chop_point=None
        self.last_position=None;self.failed_approach=0;self.audit={}
        self.tree_blocks=set();self.work_since=None;self.work_best=math.inf
        self.work_remaining=set();self.cleared_block=None
        self.clear_hits={};self.last_attack_kind=None;self.last_trunk_attack=-math.inf
        self.pickup_target=None;self.pickup_deadline=0;self.pickup_missing=0
        self.pickup_position=None;self.pickup_stalls=0;self.pickup_jumping=False
        self.pickup_goal=None;self.pickup_baseline=None;self.pickup_waypoint=None
        self.pickup_bad_yaws=[];self.pickup_visits={};self.pickup_no_route=0
        self.attack_checks={};self.reported_breaks=set();self.pickup_breaks=set()
        self.canopy_since=None;self.canopy_active=False;self.canopy_harvest=False;self.canopy_started=0
        self.canopy_progress=0;self.canopy_block=None;self.canopy_block_count=0
        self.canopy_blocked=set()
        from mc_rl.foliage_escape import FoliageEscape
        self.foliage_escape=FoliageEscape()
        self.skill_status='running';self.recovery_wait_until=0;self.recovery_attempts=0
        self.safe_positions=[];self.backtrack_target=None;self.backtracked=set()
        self.vine_clear_tries=0

    def summary(self):
        return dict(phase=self.phase,column=self.column,target=self.target,radius=self.radius,
            scan_degrees=self.scan_degrees,scan_pitch=self.scan_pitches[self.scan_band],
            land_yaw=self.land_yaw,blocked_columns=sorted(self.blocked_columns),finished=self.finished,audit=self.audit,
            pickup_target=self.pickup_target,pickup_deadline=self.pickup_deadline,
            pickup_stalls=self.pickup_stalls,tree_blocks=sorted(self.tree_blocks),
            remaining_blocks=sorted(self.work_remaining),last_progress_tick=self.work_since,
            pickup_goal=self.pickup_goal,pickup_baseline=self.pickup_baseline,
            pickup_waypoint=self.pickup_waypoint,pickup_missing=self.pickup_missing,
            canopy_active=self.canopy_active,canopy_since=self.canopy_since,
            canopy_started=self.canopy_started,canopy_blocks_cleared=self.canopy_block_count,
            foliage_escape=self.foliage_escape.summary(),skill_status=self.skill_status,
            recovery_wait_until=self.recovery_wait_until,recovery_attempts=self.recovery_attempts,
            backtrack_target=self.backtrack_target)

    def acquire(self,state,priv):
        hit=crosshair_tree(state,priv,self.radius)
        if hit is None:return False
        column=(hit['world'][0],hit['world'][2])
        if column in self.blocked_columns:return False
        corridor=direct_corridor(state,priv,hit['point'],stop_distance=1.2)
        if corridor['clear']:
            self.target=hit['point'];self.column=column;self.phase='approach'
            self.canopy_harvest=False
            self.skill_status='running';self.recovery_wait_until=0;self.backtrack_target=None
            self.land_yaw=None
            self.last_position=None
            self.edge_correction=False
            self.jumping_to_tree=False
            self.remember_tree(state,priv)
            self.audit.update(event='visible_tree_locked',hit=hit,corridor=corridor,
                scan_degrees=self.scan_degrees,projected_width=projected_trunk_width(hit['distance']))
            return True
        self.blocked_columns.add(column)
        self.audit.update(event='visible_tree_skipped',reason=corridor)
        return False

    def visible_scan_candidate(self,state,priv,full_frame=False):
        # At spawn sweep in order. While walking react to either side of the frame.
        candidates=[]
        for relative in priv.get('logs',[]):
            point=[state[k]+relative[i] for i,k in enumerate(('x','y','z'))]
            column=(math.floor(point[0]),math.floor(point[2]))
            if column in self.blocked_columns:continue
            horizontal=math.hypot(relative[0],relative[2])
            if horizontal>self.radius:continue
            bearing=math.degrees(math.atan2(-relative[0],relative[2]))
            yaw_error=wrap(bearing-state['yaw'])
            pitch=math.degrees(math.atan2(EYE-relative[1],max(.001,horizontal)))
            if not full_frame and abs(yaw_error)>2.:continue
            if not in_camera(state,relative):continue
            distance=math.hypot(horizontal,EYE-relative[1])
            if projected_trunk_width(distance)<MIN_TRUNK_WIDTH_PIXELS:continue
            visible,hit=sight_to_point(state,priv,point,column)
            if not visible or hit.get('code')!=2:continue
            candidates.append((abs(yaw_error),abs(pitch-state['pitch']),point,column,hit))
        checked=set()
        for candidate in sorted(candidates,key=lambda item:item[:2]):
            if candidate[3] in checked:continue
            checked.add(candidate[3])
            if direct_corridor(state,priv,candidate[2],stop_distance=1.2)['clear']:
                return candidate
        return None

    def start_visible_alignment(self,state,priv):
        walking=self.phase=='reposition'
        candidate=self.visible_scan_candidate(state,priv,full_frame=walking)
        if candidate is None:return None
        self.resume_phase=self.phase
        self.scan_candidate=candidate[2];self.align_steps=0;self.phase='align_scan'
        self.audit.update(event='tree_in_view' if walking else 'visible_vertical_alignment',
                          point=self.scan_candidate,hit=candidate[4],yaw_error=candidate[0])
        return self.fine_aim(state,self.scan_candidate) or 'noop'

    def fine_aim(self,state,point,tolerance=.6):
        dx,dy,dz=point[0]-state['x'],point[1]-state['y'],point[2]-state['z']
        yaw=math.degrees(math.atan2(-dx,dz))
        pitch=math.degrees(math.atan2(EYE-dy,max(.001,math.hypot(dx,dz))))
        error=wrap(yaw-state['yaw'])
        if abs(error)>=15.6:return 'turn_right' if error>0 else 'turn_left'
        if abs(error)>=3.6:return 'scan_right' if error>0 else 'scan_left'
        if abs(error)>tolerance:return 'fine_right' if error>0 else 'fine_left'
        error=pitch-state['pitch']
        if abs(error)>=15.6:return 'look_down' if error>0 else 'look_up'
        if abs(error)>tolerance:return 'fine_down' if error>0 else 'fine_up'
        return None

    def abandon(self,reason):
        if self.column:self.blocked_columns.add(tuple(self.column))
        self.phase='scan';self.target=None;self.column=None
        self.scan_degrees=0.;self.previous_scan_yaw=None;self.failed_approach=0
        self.pickup_target=None;self.pickup_until=0;self.last_attack_kind=None
        self.pickup_goal=None;self.pickup_waypoint=None;self.attack_checks.clear()
        self.audit.update(event='target_rejected',reason=reason)

    def canopy_support(self,state,priv):
        y=math.floor(state['y'])-1
        supports=[self.world_code(state,priv,(state['x']+dx,y,state['z']+dz))
                  for dx in (-.299,.299) for dz in (-.299,.299)]
        return 3 in supports and all(c in (1,2,3,10) for c in supports)

    def safe_canopy_descent(self,state,priv,cell):
        """Removing this support must leave support within a three-block descent.

        Inspect the whole player footprint. Unknown cells, liquids, sand, gravel
        and a larger air gap are never accepted as a landing surface.
        """
        if cell is None:return False
        floor=math.floor(state['y']);cell=tuple(cell)
        if cell[1] not in (floor-1,floor-2):return False
        if self.world_code(state,priv,[v+.5 for v in cell]) not in (2,3):return False
        overlapped=False
        for dx in (-.299,.299):
            for dz in (-.299,.299):
                x,z=state['x']+dx,state['z']+dz
                if (math.floor(x),math.floor(z))==(cell[0],cell[2]):overlapped=True
                landed=False
                for y in range(floor-1,floor-4,-1):
                    code=self.world_code(state,priv,(x,y,z))
                    if (math.floor(x),y,math.floor(z))==cell:code=1
                    if code in PASSABLE:continue
                    if code in (2,3,4,5,6):landed=True;break
                    return False
                if not landed:return False
        return overlapped

    def canopy_descent(self,state,priv,mem):
        # Only recover a search that remained on foliage after its initial sweep.
        # A confirmed wood target continues through the ordinary collection path.
        if not self.canopy_active:
            if self.phase not in ('scan','reposition'):
                self.canopy_since=None;return None
            if not self.canopy_support(state,priv):
                self.canopy_since=None;return None
            if self.canopy_since is None:self.canopy_since=state['ticks']
            if self.phase!='reposition' or state['ticks']-self.canopy_since<240:return None
            self.canopy_active=True;self.canopy_started=state['ticks']
            self.canopy_progress=state['ticks'];self.canopy_block=None
            self.land_yaw=None
        self.audit['phase']='canopy_descent'
        if self.canopy_block is not None:
            if self.world_code(state,priv,[v+.5 for v in self.canopy_block])==1:
                self.canopy_block_count+=1;self.canopy_progress=state['ticks'];self.canopy_block=None
        if state['ticks']-self.canopy_started>=480 or state['ticks']-self.canopy_progress>=96:
            self.canopy_active=False;self.canopy_since=state['ticks'];self.canopy_block=None
            self.audit.update(event='canopy_descent_timeout');return 'noop'
        # Never keep digging while falling. Recheck the landing before the next block.
        if abs(state['y']-round(state['y']))>.001:
            self.audit.update(event='canopy_wait_landing');return 'noop'
        if not self.canopy_support(state,priv):
            under=self.world_code(state,priv,(state['x'],math.floor(state['y'])-1,state['z']))
            if under!=2:
                self.canopy_active=False;self.canopy_since=None
                self.phase='reposition';self.scan_degrees=0.;self.previous_scan_yaw=None
                self.foliage_escape.start(state)
                self.audit.update(event='canopy_ground_reached');return 'look_level' if abs(state['pitch'])>.6 else 'noop'
        floor=math.floor(state['y'])
        candidates=[]
        for dx in (0.,-.299,.299):
            for dz in (0.,-.299,.299):
                cell=(math.floor(state['x']+dx),floor-1,math.floor(state['z']+dz))
                if cell in self.canopy_blocked:continue
                code=self.world_code(state,priv,[v+.5 for v in cell])
                if code not in (2,3):continue
                point=[state['x']+dx,floor-.5,state['z']+dz]
                if not self.safe_canopy_descent(state,priv,cell):
                    self.canopy_blocked.add(cell);continue
                candidates.append((abs(dx)+abs(dz),cell,point,code))
        if not candidates:
            self.canopy_active=False;self.canopy_since=state['ticks']
            self.audit.update(event='canopy_no_safe_descent');return 'look_level' if abs(state['pitch'])>.6 else 'noop'
        offset,cell,point,code=min(candidates,key=lambda c:c[0])
        if offset==0:
            aim='look_down' if state['pitch']<89.4 else None
        else:aim=self.fine_aim(state,point,tolerance=.6)
        self.audit.update(event='canopy_look_down',point=point)
        if aim:return aim
        hit=cast_grid(state,priv,max_distance=3.)
        native=priv.get('ray')
        if (hit.get('kind')!='block' or tuple(hit['world'])!=cell or hit.get('code')!=code or
                (native and native.get('distance',math.inf)<hit['distance']-.4 and
                 (native.get('hit')!='block' or native.get('type') not in ('leaves','leaves2','log','log2')))):
            self.audit['event']='canopy_wait_crosshair';return 'noop'
        if code==2:
            # The downward view has now seen an actual trunk. Use normal acquisition,
            # carving, pickup and backpack confirmation rather than a special reward.
            if self.acquire(state,priv):
                self.canopy_active=False;self.canopy_since=None
                self.canopy_harvest=True
                self.audit['event']='canopy_trunk_acquired';return 'noop'
            self.canopy_blocked.add(cell);return 'noop'
        self.canopy_block=cell
        self.audit.update(event='canopy_clear_leaf',point=point,landing_checked=True)
        # One native action (two ticks) allows a new observation before continuing.
        return 'mine_hold'

    def observed_logs(self,state,priv):
        blocks={}
        for relative in priv.get('logs',[]):
            point=[state[k]+float(relative[i]) for i,k in enumerate(('x','y','z'))]
            cell=tuple(math.floor(v+1e-5) for v in point)
            blocks[cell]=[v+.5 for v in cell]
        return blocks

    def remember_tree(self,state,priv):
        blocks=self.observed_logs(state,priv)
        self.tree_blocks={p for p in blocks if (p[0],p[2])==tuple(self.column)}
        todo=list(self.tree_blocks)
        while todo:
            p=todo.pop()
            for axis in range(3):
                for delta in (-1,1):
                    q=list(p);q[axis]+=delta;q=tuple(q)
                    if (q in blocks and q not in self.tree_blocks and
                            math.hypot(q[0]-self.column[0],q[2]-self.column[1])<=4.):
                        self.tree_blocks.add(q);todo.append(q)
        if self.target is None and self.tree_blocks:
            self.target=blocks[min(self.tree_blocks,key=lambda cell:math.dist(blocks[cell],(state['x'],state['y']+EYE,state['z'])))]
        self.work_since=state['ticks'];self.work_best=math.inf
        self.work_remaining=set(self.tree_blocks);self.clear_hits={};self.cleared_block=None
        self.pickup_target=None;self.pickup_deadline=0;self.pickup_missing=0
        self.pickup_position=None;self.pickup_stalls=0;self.pickup_jumping=False
        self.last_trunk_attack=-math.inf;self.last_attack_kind=None
        self.pickup_goal=None;self.pickup_baseline=None;self.pickup_waypoint=None
        self.pickup_bad_yaws=[];self.pickup_visits={};self.pickup_no_route=0
        self.attack_checks.clear()

    def world_code(self,state,priv,point):
        geometry=grid_geometry(priv)
        if geometry is None:return None
        offset=priv.get('grid_offset',tuple(math.floor(state[k])-state[k] for k in ('x','y','z')))
        cell=tuple(math.floor(point[i])-int(round(state[k]+offset[i])) for i,k in enumerate(('x','y','z')))
        return voxel_code(geometry,cell)

    def clear_obstacle(self,state,priv,point,allow_trunk=False):
        if point is None:return None
        eye=(state['x'],state['y']+EYE,state['z'])
        hit=cast_grid(state,priv,np.asarray(point)-eye,4.)
        is_trunk=hit.get('code')==2 and tuple(hit['world']) in self.tree_blocks and allow_trunk
        if (hit.get('code')!=3 and not is_trunk) or hit['distance']>4.:return None
        kind='trunk' if is_trunk else 'leaf'
        key=tuple(hit['world'])
        if self.clear_hits.get(key,0)>=10:return None
        aim=self.fine_aim(state,hit['point'])
        self.audit.update(event='clear_'+kind+'_aim',point=hit['point'])
        if aim:return aim
        # Verify the actual crosshair after turning and respect a nearer native hit.
        actual=cast_grid(state,priv,max_distance=4.)
        native=priv.get('ray')
        if (actual.get('code')!=hit['code'] or tuple(actual['world'])!=key or
                (native and native.get('distance',math.inf)<actual['distance']-.4 and
                 (native.get('hit')!='block' or native.get('type') not in (('log','log2') if is_trunk else ('leaves','leaves2'))))):
            return None
        self.clear_hits[key]=self.clear_hits.get(key,0)+1
        self.cleared_block=hit['point'];self.last_attack_kind=kind
        if is_trunk:
            self.last_chop_point=hit['point'];self.watch_attack(state,hit['point'])
        self.audit.update(event='clear_'+kind+'_chop',point=hit['point'],attempt=self.clear_hits[key])
        return 'chop'

    def path_obstacle(self,state,priv,point):
        # Inspect the next body-sized part of a pickup path, including step headroom.
        dx,dz=point[0]-state['x'],point[2]-state['z'];dist=math.hypot(dx,dz)
        if dist<.01:return None
        floor=math.floor(state['y'])
        for t in np.arange(.15,min(dist,1.8)+.01,.15):
            cx,cz=state['x']+dx/dist*t,state['z']+dz/dist*t
            samples=[(cx+sx,cz+sz) for sx in (-.299,.299) for sz in (-.299,.299)]
            feet=[self.world_code(state,priv,(x,floor,z)) for x,z in samples]
            if any(c in (None,7,8) for c in feet):return None
            top=floor+2 if any(c not in (1,3,10) for c in feet) else floor+1
            for y in range(floor,top+1):
                for x,z in samples:
                    p=[math.floor(x)+.5,y+.5,math.floor(z)+.5]
                    if self.world_code(state,priv,p)==3 or (tuple(math.floor(v) for v in p) in self.tree_blocks and self.world_code(state,priv,p)==2):
                        hit=cast_grid(state,priv,np.asarray(p)-(state['x'],state['y']+EYE,state['z']),4.)
                        if hit.get('code')==3 or (hit.get('code')==2 and tuple(hit['world']) in self.tree_blocks):return hit['point']
            floor=top-1
        return None

    def watch_attack(self,state,point):
        key=tuple(math.floor(v) for v in point)
        if key not in self.reported_breaks:
            old=self.attack_checks.get(key)
            self.attack_checks[key]=(state['ticks'],old[1] if old else state['log'])

    def check_attacked_blocks(self,state,priv):
        # A broken block starts a collection obligation, including when the item
        # entity is delayed. Neither breaking nor disappearance proves pickup.
        for key,(tick,inventory) in list(self.attack_checks.items()):
            point=[v+.5 for v in key]
            code=self.world_code(state,priv,point)
            if code==1:
                self.reported_breaks.add(key);del self.attack_checks[key]
                if self.pickup_goal is None:
                    self.begin_pickup(state,point,inventory)
                self.pickup_breaks.add(key)
                self.pickup_goal=self.pickup_baseline+max(1,len(self.pickup_breaks))
                self.audit['broken_log_point']=point
            elif state['ticks']-tick>32:
                del self.attack_checks[key]

    def begin_pickup(self,state,point,baseline):
        self.pickup_baseline=baseline;self.pickup_goal=baseline+1;self.pickup_breaks=set()
        self.pickup_target=list(point);self.pickup_deadline=state['ticks']+320
        self.pickup_missing=0;self.pickup_position=None;self.pickup_stalls=0
        self.pickup_jumping=False;self.pickup_waypoint=None
        self.pickup_bad_yaws=[];self.pickup_visits={};self.pickup_no_route=0

    def fail_pickup(self,state,reason):
        goal=self.pickup_goal
        self.abandon(reason)
        self.audit.update(event='pickup_failed',reason=reason,
                          expected_logs=goal,actual_logs=state['log'])
        return 'noop'

    def pickup_route(self,state,priv,point):
        # Choose short collision-checked steps so a blocked distant endpoint
        # does not prevent approaching the obstacle or collecting from its side.
        position=np.asarray((state['x'],state['y'],state['z']),float)
        distance=math.hypot(point[0]-state['x'],point[2]-state['z'])
        if self.pickup_waypoint is not None:
            waypoint=self.pickup_waypoint
            left=math.hypot(waypoint[0]-position[0],waypoint[2]-position[2])
            route=direct_corridor(state,priv,waypoint,0.,True)
            if left>.3 and route['clear'] and self.pickup_stalls<3:
                return waypoint,route
            self.pickup_waypoint=None
        heading=math.degrees(math.atan2(-(point[0]-state['x']),point[2]-state['z']))
        choices=[]
        for angle in (0,-30,30,-60,60,-90,90,-135,135,180):
            yaw=heading+angle
            if any(abs(wrap(yaw-bad))<20 for bad in self.pickup_bad_yaws):continue
            length=min(.65,max(.15,distance-.55)) if angle==0 else .65
            dx,_,dz=direction_from_angles(yaw,0.)
            waypoint=[state['x']+dx*length,state['y'],state['z']+dz*length]
            route=direct_corridor(state,priv,waypoint,0.,True)
            if not route['clear']:continue
            cell=(round(waypoint[0]*2),round(waypoint[2]*2))
            left=math.hypot(waypoint[0]-point[0],waypoint[2]-point[2])
            score=left+.25*self.pickup_visits.get(cell,0)+.001*abs(angle)
            choices.append((score,waypoint,route,cell))
        if not choices:return None,None
        _,waypoint,route,cell=min(choices,key=lambda q:q[0])
        self.pickup_visits[cell]=self.pickup_visits.get(cell,0)+1
        self.pickup_waypoint=waypoint;self.pickup_stalls=0
        return waypoint,route

    def collect_drop(self,state,priv,mem):
        if self.pickup_goal is not None and state['log']>=self.pickup_goal:
            self.audit.update(event='pickup_inventory_confirmed',
                              expected_logs=self.pickup_goal,actual_logs=state['log'])
            self.pickup_goal=None;self.pickup_target=None;self.pickup_waypoint=None
            self.pickup_position=None;self.pickup_stalls=0;self.pickup_jumping=False
            return 'noop'
        drops=[]
        for entity in priv.get('entities',[]):
            if entity['name'] not in ('log','log2'):continue
            p=[state['x']+entity['dx'],state['y']+entity['dy'],state['z']+entity['dz']]
            distance=math.hypot(entity['dx'],entity['dz'])
            near_tree=self.last_chop_point and math.hypot(p[0]-self.last_chop_point[0],p[2]-self.last_chop_point[2])<=4.
            near_goal=self.pickup_target and math.hypot(p[0]-self.pickup_target[0],p[2]-self.pickup_target[2])<=2.
            if distance<=6. and (near_tree or near_goal):drops.append((distance,p))
        if self.pickup_goal is None:
            if not drops or state['ticks']-self.last_trunk_attack>96:return None
            self.begin_pickup(state,min(drops,key=lambda q:q[0])[1],state['log'])
        self.audit.update(phase='pickup',expected_logs=self.pickup_goal,actual_logs=state['log'])
        if state['ticks']>=self.pickup_deadline:return self.fail_pickup(state,'pickup_timeout')
        if drops:
            distance,p=min(drops,key=lambda q:q[0]);self.pickup_missing=0
            self.pickup_target=p
        else:
            self.pickup_missing+=1;p=self.pickup_target
            # Wait briefly for falling items or delayed sensors, then approach the
            # recorded position while retaining the unconfirmed inventory goal.
            if self.pickup_missing<=3:
                self.audit['event']='pickup_wait_observation';return 'noop'
            distance=math.hypot(p[0]-state['x'],p[2]-state['z'])
        self.audit.update(event='visible_drop_pickup' if drops else 'pickup_last_seen',
                          point=p,distance=distance,pickup_deadline=self.pickup_deadline)
        if (self.pickup_jumping and abs(state['y']-round(state['y']))>.001
                and mem.last_macro in ('forward','forward_jump')):
            self.pickup_position=(state['x'],state['y'],state['z'])
            self.audit['event']='pickup_airborne';return 'forward'
        self.pickup_jumping=False
        if self.pickup_position is not None and mem.last_macro in ('forward','forward_jump'):
            moved=math.dist(self.pickup_position,(state['x'],state['y'],state['z']))
            self.pickup_stalls=self.pickup_stalls+1 if moved<.05 else 0
        if self.pickup_stalls>=3:
            self.pickup_bad_yaws.append(state['yaw']);self.pickup_waypoint=None
        route=direct_corridor(state,priv,p,stop_distance=.35,dry_land=True)
        if not route['clear']:
            obstacle=self.path_obstacle(state,priv,p)
            action=self.clear_obstacle(state,priv,obstacle,allow_trunk=True)
            if action:return action
        if distance<.55 and abs(p[1]-state['y'])<1.3:
            self.audit['event']='pickup_wait_inventory';return 'noop'
        waypoint,route=self.pickup_route(state,priv,p)
        if waypoint is None:
            self.pickup_no_route+=1
            self.audit['event']='pickup_route_retry'
            if self.pickup_no_route>=3:return self.fail_pickup(state,'pickup_no_safe_local_route')
            return 'noop'
        self.pickup_no_route=0
        heading=[waypoint[0],state['y']+EYE,waypoint[2]]
        aim=self.fine_aim(dict(state,pitch=0.),heading,tolerance=3.)
        if aim:return aim
        if abs(state['pitch'])>3.:return 'look_level'
        self.pickup_position=(state['x'],state['y'],state['z'])
        self.pickup_jumping=route.get('jump',False)
        self.audit.update(event='pickup_move',waypoint=waypoint,corridor=route)
        return 'forward_jump' if self.pickup_jumping else 'forward'

    def choose_land_heading(self,state,priv):
        """Prefer long dry passages and higher ground, breaking ties by turn size."""
        for length in (10.,6.,3.,1.5):
            options=[]
            for step in range(-11,13):
                yaw=wrap(state['yaw']+self.direction*step*15.)
                if any(abs(wrap(yaw-bad))<22.5 for bad in self.failed_headings):
                    continue
                route=land_corridor(state,priv,yaw,length)
                if route['clear']:
                    options.append((route['end_height'],-abs(step),step,yaw))
            if options:
                return max(options)[-1],length
        return None,0.

    def backtrack_action(self,state,priv):
        if self.backtrack_target is None:
            for point in reversed(self.safe_positions):
                distance=math.hypot(point[0]-state['x'],point[2]-state['z'])
                key=(round(point[0],1),round(point[2],1))
                if .6<=distance<=3. and key not in self.backtracked:
                    if direct_corridor(state,priv,point,.3,True)['clear']:
                        self.backtrack_target=point[:];self.backtracked.add(key);break
        if self.backtrack_target is None:return None
        point=self.backtrack_target
        if math.hypot(point[0]-state['x'],point[2]-state['z'])<.35:
            self.backtrack_target=None;self.land_yaw=None;self.blocked_columns.clear()
            self.audit['event']='recovery_backtrack_arrived';return 'noop'
        route=direct_corridor(state,priv,point,.3,True)
        if not route['clear']:
            self.backtrack_target=None;return None
        self.skill_status='recovering'
        self.audit.update(event='recovery_backtrack',point=point)
        aim=self.fine_aim(dict(state,pitch=0.),[point[0],state['y']+EYE,point[2]])
        if aim:return aim
        if abs(state['pitch'])>.6:return 'look_level'
        return 'forward_jump' if route.get('jump') else 'forward'

    def walk_land(self,state,priv,mem):
        if self.acquire(state,priv):return 'noop'
        alignment=self.start_visible_alignment(state,priv)
        if alignment:return alignment
        if abs(state['pitch'])>.6:return 'look_level'
        position=(state['x'],state['z'])
        if self.land_position is not None and mem.last_macro in ('forward','forward_jump'):
            moved=math.dist(position,self.land_position)
            self.land_stalls=self.land_stalls+1 if moved<.05 else 0
            if moved>.15:self.failed_headings.clear()
        self.land_position=None
        # During a jump the floor is temporarily too far below the player.
        # Keep the heading until landing, without initiating another jump.
        airborne=abs(state['y']-round(state['y']))>.001
        if airborne and self.land_yaw is not None:
            self.audit.update(event='land_airborne')
            return 'forward' if mem.last_macro in ('forward','forward_jump') else 'noop'

        route=None
        if self.land_yaw is not None:
            route=land_corridor(state,priv,self.land_yaw,1.5)
            if not route['clear'] or self.land_stalls>=3:
                self.audit.update(reason='stalled' if self.land_stalls>=3 else route['reason'],
                                  previous_yaw=self.land_yaw)
                self.failed_headings.append(self.land_yaw)
                self.land_yaw=None
        if self.land_yaw is None:
            self.land_yaw,length=self.choose_land_heading(state,priv)
            self.land_stalls=0
            if self.land_yaw is None:
                waypoint=self.foliage_escape.plan(state,priv)
                if waypoint is not None:
                    self.foliage_escape.start(state,waypoint)
                    return self.foliage_escape.act(self,state,priv,mem)
                retreat=self.backtrack_action(state,priv)
                if retreat is not None:return retreat
                self.skill_status='blocked';self.recovery_attempts+=1
                self.recovery_wait_until=state['ticks']+20
                self.audit.update(event='skill_blocked',reason='no_safe_local_route',
                                  recovery_attempts=self.recovery_attempts)
                return 'noop'
            self.audit.update(event='land_heading_selected',clear_length=length)
            route=land_corridor(state,priv,self.land_yaw,1.5)
        error=wrap(self.land_yaw-state['yaw'])
        if abs(error)>.6:
            self.audit['event']=self.audit['event'] or 'land_heading_turn'
            if abs(error)>=14.5:return 'turn_right' if error>0 else 'turn_left'
            if abs(error)>=3.:return 'scan_right' if error>0 else 'scan_left'
            return 'fine_right' if error>0 else 'fine_left'
        self.land_position=position
        self.blocked_columns.clear()
        self.audit.update(event=self.audit['event'] or 'land_forward',corridor=route)
        return 'forward_jump' if route['jump'] else 'forward'

    def act(self,state,priv,mem):
        self.audit=dict(phase=self.phase,event=None)
        if self.last_log is None:self.last_log=state['log']
        gained=state['log']>self.last_log;self.last_log=state['log']
        if gained:self.skill_status='running';self.backtracked.clear()
        # A skill stall never marks the whole episode finished.
        self.finished=False
        pos=[state[k] for k in ('x','y','z')]
        if mem.last_macro in ('forward','forward_jump') and abs(state['y']-round(state['y']))<.001:
            if not self.safe_positions or math.dist(pos,self.safe_positions[-1])>.5:
                self.safe_positions=(self.safe_positions+[pos])[-24:]
                self.skill_status='running'
        ray=priv.get('ray') or {}
        if ray.get('hit')=='block' and ray.get('type')=='vine' and ray.get('distance',math.inf)<=3.:
            self.vine_clear_tries+=1
            if self.vine_clear_tries<=8:
                self.audit.update(event='clear_vine_contact',attempt=self.vine_clear_tries)
                return 'mine_hold'
        else:self.vine_clear_tries=0
        if state['ticks']<self.recovery_wait_until:
            self.audit.update(event='recovery_observe',reason='await_fresh_observation');return 'noop'
        if self.skill_status=='blocked':
            self.skill_status='recovering';self.blocked_columns.clear()
            self.land_yaw=None;self.land_stalls=0
        if self.backtrack_target is not None:
            retreat=self.backtrack_action(state,priv)
            if retreat is not None:return retreat
        escape=self.foliage_escape.act(self,state,priv,mem)
        if escape is not None:return escape
        descent=self.canopy_descent(state,priv,mem)
        if descent is not None:return descent
        if self.phase=='align_scan':
            if self.acquire(state,priv):return 'noop'
            self.align_steps+=1
            column=(math.floor(self.scan_candidate[0]),math.floor(self.scan_candidate[2]))
            visible,hit=sight_to_point(state,priv,self.scan_candidate,column)
            aim=self.fine_aim(state,self.scan_candidate)
            if visible and hit.get('code')==2 and aim and self.align_steps<32:return aim
            self.blocked_columns.add(column);self.phase=self.resume_phase
            self.audit.update(event='visible_alignment_rejected');return 'noop'
        if self.phase=='reposition':
            return self.walk_land(state,priv,mem)
        if self.phase=='scan':
            pitch=self.scan_pitches[self.scan_band]
            if abs(state['pitch']-pitch)>.6:
                if abs(state['pitch']-pitch)>=15.6:return 'look_down' if state['pitch']<pitch else 'look_up'
                return 'fine_down' if state['pitch']<pitch else 'fine_up'
            if self.previous_scan_yaw is not None:
                self.scan_degrees+=abs(wrap(state['yaw']-self.previous_scan_yaw))
            self.previous_scan_yaw=state['yaw']
            if self.acquire(state,priv):return 'noop'
            alignment=self.start_visible_alignment(state,priv)
            if alignment:return alignment
            if self.scan_degrees>=360.:
                self.scan_band=(self.scan_band+1)%len(self.scan_pitches)
                self.scan_degrees=0.;self.previous_scan_yaw=None
                if self.scan_band==0:
                    self.phase='reposition';self.land_yaw=None;self.land_position=None
                    self.failed_headings.clear()
                    self.audit.update(event='no_visible_reachable_tree')
                    return 'noop'
            return 'scan_right' if self.direction>0 else 'scan_left'

        # Retain a bounded tree component after its initially selected column is gone.
        blocks=self.observed_logs(state,priv)
        if self.work_since is None:self.remember_tree(state,priv)
        remaining=set(blocks)&self.tree_blocks
        distance=math.hypot(self.target[0]-state['x'],self.target[2]-state['z'])
        progress=gained or bool(self.work_remaining-remaining) or distance<self.work_best-.25
        if self.cleared_block is not None and self.world_code(state,priv,self.cleared_block)==1:
            progress=True;self.cleared_block=None
        if progress:self.work_since=state['ticks']
        self.work_best=min(self.work_best,distance);self.work_remaining=remaining
        if self.pickup_goal is None and state['ticks']-self.work_since>=320:
            self.abandon('tree_no_progress_timeout');return 'noop'
        if mem.last_macro=='chop' and self.last_attack_kind=='trunk':
            self.last_trunk_attack=state['ticks']
        self.last_attack_kind=None
        self.check_attacked_blocks(state,priv)
        pickup=self.collect_drop(state,priv,mem)
        if pickup is not None:return pickup
        points=[point for cell,point in blocks.items() if (cell[0],cell[2])==tuple(self.column)]
        if not points:
            alternatives=[]
            for cell in remaining:
                point=blocks[cell];column=(cell[0],cell[2])
                visible,hit=sight_to_point(state,priv,point,column)
                if visible and hit.get('code')==2:
                    alternatives.append((math.dist(point,(state['x'],state['y']+EYE,state['z'])),point,column))
            if alternatives:
                _,self.target,self.column=min(alternatives)
                self.phase='approach';self.edge_correction=False
                self.audit.update(event='connected_branch_selected',point=self.target)
                return self.fine_aim(state,self.target) or 'noop'
            # A known adjacent branch may be behind a reachable leaf.
            for cell in sorted(remaining,key=lambda c:math.dist(blocks[c],(state['x'],state['y']+EYE,state['z']))):
                _,hit=sight_to_point(state,priv,blocks[cell],(cell[0],cell[2]))
                action=self.clear_obstacle(state,priv,hit.get('point')) if hit.get('code')==3 else None
                if action:return action
            self.abandon('locked_tree_exhausted_or_unreachable');return 'noop'
        # Keep looking at a still present block in the same trunk; prefer reachable height.
        points.sort(key=lambda p:abs(p[1]-(state['y']+EYE)))
        visible_points=[p for p in points if sight_to_point(state,priv,p,self.column)[0]]
        if not visible_points:
            _,obstacle=sight_to_point(state,priv,points[0],self.column)
            if obstacle.get('code')==3:
                action=self.clear_obstacle(state,priv,obstacle.get('point'))
                if action:return action
            self.abandon('line_of_sight_blocked');self.audit['obstacle']=obstacle;return 'noop'
        self.target=visible_points[0]
        horizontal=math.hypot(self.target[0]-state['x'],self.target[2]-state['z'])
        # The route was checked at takeoff. Tracking the changing eye height
        # with camera-only actions releases forward and cancels a step climb.
        if (self.jumping_to_tree and mem.last_macro in ('forward_jump','forward')
                and abs(state['y']-round(state['y']))>.001 and horizontal>2.):
            self.audit['event']='approach_airborne'
            return 'forward'
        self.jumping_to_tree=False
        hit=crosshair_tree(state,priv,self.radius) if horizontal<=3.2 else None
        matches=hit and (hit['world'][0],hit['world'][2])==self.column
        if self.edge_correction:
            self.edge_correction=False
            if not matches or hit['distance']>4.:
                self.abandon('edge_correction_failed');return 'noop'
        else:
            aim=self.fine_aim(state,self.target)
            if aim:return aim
        if horizontal>3.2 or (matches and hit['distance']>4. and horizontal>1.4):
            # A trunk on a slope can be close horizontally but still beyond reach.
            corridor=direct_corridor(state,priv,self.target,stop_distance=2. if horizontal>3.2 else 1.2)
            if not corridor['clear']:
                self.abandon('approach_corridor_blocked');self.audit['corridor']=corridor;return 'noop'
            position=(state['x'],state['z'])
            moved=math.dist(position,self.last_position) if self.last_position else 1.
            self.failed_approach=self.failed_approach+1 if moved<.05 else 0
            self.last_position=position
            if self.failed_approach>=3:self.abandon('movement_stalled');return 'noop'
            self.audit['event']='visible_target_approach'
            self.jumping_to_tree=corridor.get('jump',False)
            return 'forward_jump' if corridor.get('jump') else 'forward'
        if matches and hit['distance']<=4.:
            if (self.canopy_harvest and hit['world'][1]<math.floor(state['y']) and
                    not self.safe_canopy_descent(state,priv,hit['world'])):
                self.abandon('unsafe_canopy_log_drop');return 'noop'
            self.phase='chop';self.last_chop_point=self.target
            self.last_attack_kind='trunk'
            self.watch_attack(state,hit['point'])
            self.audit.update(event='locked_visible_trunk_chop',hit=hit)
            return 'chop'
        # Rounding to a whole degree can put the crosshair just below the trunk.
        # Predict one step, then require a fresh observation before attacking.
        for delta,action in ((-1.,'fine_up'),(1.,'fine_down')):
            probe=dict(state,pitch=state['pitch']+delta)
            predicted=crosshair_tree(probe,dict(priv,ray=None),self.radius)
            if (predicted and predicted['distance']<=4. and
                    (predicted['world'][0],predicted['world'][2])==self.column):
                self.edge_correction=True
                self.audit.update(event='adjust_trunk_edge')
                return action
        self.abandon('crosshair_does_not_match_locked_trunk');return 'noop'
