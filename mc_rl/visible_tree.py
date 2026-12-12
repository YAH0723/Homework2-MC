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
        if code!=1:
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
                    if any(voxel_code(geometry,(bx,yy-origin_floor[1],bz))!=1 for yy in (y,y+1)):
                        body_clear=False
            if dry_land and any(code in (None,7,8) for code in supports):
                continue
            if body_clear and any(code is not None and code not in (1,7,8) for code in supports):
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

    def summary(self):
        return dict(phase=self.phase,column=self.column,target=self.target,radius=self.radius,
            scan_degrees=self.scan_degrees,scan_pitch=self.scan_pitches[self.scan_band],
            land_yaw=self.land_yaw,blocked_columns=sorted(self.blocked_columns),finished=self.finished,audit=self.audit)

    def acquire(self,state,priv):
        hit=crosshair_tree(state,priv,self.radius)
        if hit is None:return False
        column=(hit['world'][0],hit['world'][2])
        if column in self.blocked_columns:return False
        corridor=direct_corridor(state,priv,hit['point'],stop_distance=1.2)
        if corridor['clear']:
            self.target=hit['point'];self.column=column;self.phase='approach'
            self.land_yaw=None
            self.last_position=None
            self.edge_correction=False
            self.jumping_to_tree=False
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
        self.audit.update(event='target_rejected',reason=reason)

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
                self.finished=True
                self.audit.update(event='no_safe_observation_route')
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
        if self.finished:return 'noop'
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

        # The target is a locked world column, never the nearest hidden tree.
        points=[]
        for point in priv.get('logs',[]):
            world=[state[k]+point[i] for i,k in enumerate(('x','y','z'))]
            if (math.floor(world[0]),math.floor(world[2]))==tuple(self.column):points.append(world)
        if mem.last_macro=='chop':self.pickup_until=state['ticks']+48
        if state['ticks']<self.pickup_until:
            drops=[]
            for entity in priv.get('entities',[]):
                if entity['name'] not in ('log','log2'):continue
                point=[state['x']+entity['dx'],state['y']+entity['dy']+.2,state['z']+entity['dz']]
                if math.hypot(entity['dx'],entity['dz'])>4.5:continue
                visible,_=sight_to_point(state,priv,point)
                corridor=direct_corridor(state,priv,point,stop_distance=1.2)
                if visible and corridor['clear']:drops.append((math.hypot(entity['dx'],entity['dz']),point,corridor))
            if drops:
                distance,point,corridor=min(drops,key=lambda item:item[0])
                aim=self.fine_aim(state,point,1.)
                self.audit.update(event='visible_drop_pickup',point=point)
                if aim:return aim
                return 'forward_jump' if corridor.get('jump') else 'forward'
            self.pickup_until=0
        if not points:
            self.abandon('locked_column_exhausted');return 'noop'
        # Keep looking at a still present block in the same trunk; prefer reachable height.
        points.sort(key=lambda p:abs(p[1]-(state['y']+EYE)))
        visible_points=[p for p in points if sight_to_point(state,priv,p,self.column)[0]]
        if not visible_points:
            _,obstacle=sight_to_point(state,priv,points[0],self.column)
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
            self.phase='chop';self.last_chop_point=self.target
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
