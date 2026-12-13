"""Teacher-only local foliage clearance, followed by observed movement or acquisition."""
import math
import numpy as np
from mc_rl.visible_tree import (EYE,grid_geometry,voxel_code,cast_grid,
                                direct_corridor,land_corridor,direction_from_angles)

class FoliageEscape:
    def __init__(self):
        self.active=False;self.started=0;self.progress=0;self.waypoint=None
        self.clear_point=None;self.origin=None;self.last_position=None
        self.cleared=0;self.stalls=0;self.reason=None

    def start(self,state,waypoint=None):
        self.active=True;self.started=state['ticks'];self.progress=state['ticks']
        self.origin=[state[k] for k in ('x','y','z')]
        self.last_position=None;self.clear_point=None;self.waypoint=waypoint
        self.cleared=0;self.stalls=0;self.reason=None

    def summary(self):
        return dict(active=self.active,waypoint=self.waypoint,clear_point=self.clear_point,
                    started=self.started,last_progress=self.progress,cleared=self.cleared,reason=self.reason)

    def virtual_path(self,state,priv,point):
        geometry=grid_geometry(priv)
        if geometry is None:return None
        floor=math.floor(state['y']);offset=priv.get('grid_offset',(0.,0.,0.))
        origin=[round(state[k]+offset[i]) for i,k in enumerate(('x','y','z'))]
        virtual=dict(priv,grid=np.asarray(priv['grid']).copy())
        cells,lo,shape=grid_geometry(virtual)
        # Only foliage at body height or above may be removed. Keep support,
        # trunks, soil, walls and liquids unchanged during route simulation.
        for y in range(shape[1]):
            if origin[1]+lo[1]+y>=floor:cells[y][cells[y]==3]=1
        route=direct_corridor(state,virtual,point,0.,True)
        if not route['clear']:return None
        dx,dz=point[0]-state['x'],point[2]-state['z'];distance=math.hypot(dx,dz)
        if distance<.01:return dict(route=route,leaves=set())
        leaves=set()
        for t in np.linspace(0.,distance,int(math.ceil(distance/.25))+1):
            x,z=state['x']+dx/distance*t,state['z']+dz/distance*t
            prefix=direct_corridor(state,virtual,(x,state['y'],z),0.,True)
            height=prefix.get('end_height',floor)
            for sx in (-.299,.299):
                for sz in (-.299,.299):
                    for y in (height,height+1):
                        cell=(math.floor(x+sx),y,math.floor(z+sz))
                        rel=tuple(cell[i]-origin[i] for i in range(3))
                        if y>=floor and voxel_code(geometry,rel)==3:leaves.add(cell)
        return dict(route=route,leaves=leaves)

    def first_leaf(self,state,priv,leaves):
        eye=np.asarray((state['x'],state['y']+EYE,state['z']))
        hits=[]
        for cell in leaves:
            point=np.asarray(cell,float)+.5
            hit=cast_grid(state,priv,point-eye,4.)
            if hit.get('code')==3 and hit['world'][1]>=math.floor(state['y']):
                hits.append((hit['distance'],hit['point']))
        return min(hits,key=lambda h:h[0])[1] if hits else None

    def plan(self,state,priv):
        choices=[]
        for length in (1.2,2.,2.8):
            for delta in (0,-45,45,-90,90,-135,135,180):
                yaw=state['yaw']+delta;dx,_,dz=direction_from_angles(yaw,0.)
                point=[state['x']+dx*length,state['y'],state['z']+dz*length]
                path=self.virtual_path(state,priv,point)
                if path is None:continue
                if path['leaves'] and self.first_leaf(state,priv,path['leaves']) is None:continue
                choices.append((len(path['leaves'])+.25*length+.001*abs(delta),point))
        return min(choices,key=lambda c:c[0])[1] if choices else None

    def finish(self,policy,state,reason):
        self.active=False;self.reason=reason
        policy.audit.update(event=reason,foliage=self.summary())
        policy.blocked_columns.clear();policy.land_yaw=None
        policy.phase='reposition';policy.land_position=None;policy.land_stalls=0
        return 'noop'

    def act(self,policy,state,priv,mem):
        if not self.active:return None
        policy.audit['phase']='foliage_escape'
        if self.clear_point is not None and policy.world_code(state,priv,self.clear_point)==1:
            self.cleared+=1;self.progress=state['ticks'];self.clear_point=None
            policy.blocked_columns.clear()
        if self.last_position is not None:
            moved=math.dist(self.last_position,[state[k] for k in ('x','y','z')])
            if moved>.1:self.progress=state['ticks'];self.stalls=0
            elif mem.last_macro in ('forward','forward_jump'):self.stalls+=1
        self.last_position=[state[k] for k in ('x','y','z')]
        if state['ticks']-self.started>=480 or state['ticks']-self.progress>=128:
            return self.finish(policy,state,'foliage_escape_timeout')
        if abs(state['y']-round(state['y']))>.001:
            policy.audit['event']='foliage_wait_landing'
            return 'forward' if mem.last_macro in ('forward','forward_jump') else 'noop'
        if policy.acquire(state,priv):
            self.active=False;self.reason='tree_acquired'
            policy.audit['event']='foliage_tree_acquired';return 'noop'
        if self.stalls>=3:self.waypoint=None;self.clear_point=None;self.stalls=0
        if self.waypoint is None:self.waypoint=self.plan(state,priv)
        if self.waypoint is None:return self.finish(policy,state,'foliage_no_safe_exit')
        remaining=math.hypot(self.waypoint[0]-state['x'],self.waypoint[2]-state['z'])
        moved=math.hypot(state['x']-self.origin[0],state['z']-self.origin[2])
        route=direct_corridor(state,priv,self.waypoint,0.,True)
        if moved>=.7 and route['clear']:
            return self.finish(policy,state,'foliage_exit_observed')
        if remaining<.3:
            self.waypoint=None;policy.audit['event']='foliage_replan';return 'noop'
        if route['clear']:
            if abs(state['pitch'])>.6:return 'look_level'
            aim=policy.fine_aim(dict(state,pitch=0),[self.waypoint[0],state['y']+EYE,self.waypoint[2]])
            if aim:return aim
            policy.audit.update(event='foliage_exit_move',waypoint=self.waypoint,corridor=route)
            return 'forward_jump' if route.get('jump') else 'forward'
        path=self.virtual_path(state,priv,self.waypoint)
        if path is None:
            self.waypoint=None;self.clear_point=None;policy.audit['event']='foliage_replan';return 'noop'
        if self.clear_point is None:self.clear_point=self.first_leaf(state,priv,path['leaves'])
        if self.clear_point is None:
            self.waypoint=None;policy.audit['event']='foliage_replan';return 'noop'
        aim=policy.fine_aim(state,self.clear_point)
        policy.audit.update(event='foliage_clear_aim',point=self.clear_point,waypoint=self.waypoint)
        if aim:return aim
        hit=cast_grid(state,priv,max_distance=4.)
        cell=tuple(math.floor(v) for v in self.clear_point)
        native=priv.get('ray')
        if (hit.get('code')!=3 or tuple(hit['world'])!=cell or
                (native and native.get('distance',math.inf)<hit['distance']-.4 and
                 (native.get('hit')!='block' or native.get('type') not in ('leaves','leaves2')))):
            policy.audit['event']='foliage_wait_crosshair';return 'noop'
        policy.audit['event']='foliage_clear_leaf'
        return 'mine_hold'
