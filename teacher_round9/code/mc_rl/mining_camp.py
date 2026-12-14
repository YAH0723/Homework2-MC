"""Daylight trench -> coal torches -> lit staircase and a returnable underground camp.

All macros expand to the unchanged course's legal bottom-level actions.
"""
from collections import deque
import math
from mc_rl.daylight_roof import DaylightRoof
from mc_rl.layered_trench import LayeredTrench
from mc_rl.tasks import NIGHT_TICK

AIR=1
SOLID={2,4,5,6,10,12}
MINEABLE={2,3,4,5,6}

def cell(s):
    return (math.floor(s['x']),round(s['y']),math.floor(s['z']))

def centre(k):
    return (k[0]+.5,k[1]+.5,k[2]+.5)

def add(k,dx=0,dy=0,dz=0):
    return (k[0]+dx,k[1]+dy,k[2]+dz)

class MiningCamp:
    def __init__(self):
        from mc_rl.wood_preparation import WoodPreparation
        self.preparation=WoodPreparation()
        from mc_rl.night_fallback import NightFallback
        from mc_rl.camp_cooking import CampCooking
        self.emergency=NightFallback();self.cooking=CampCooking()
        self.night_tick=NIGHT_TICK
        self.roof=DaylightRoof()
        self.trench=LayeredTrench()
        self.route_waypoint=None;self.route_destination=None
        self.stone_reached=False;self.stone_level=None;self.stone_mined=0
        self.workface_stone_start=0
        self.cut_pending=None;self.rock_steps=0;self.last_cobblestone=None
        self.phase='supplies';self.entry=None;self.direction=None;self.right=None
        self.path=[];self.open=set();self.known={};self.torches=set();self.pending_torch=None
        self.pending=None;self.pending_since=0;self.target=None;self.target_since=0;self.swings=0
        self.room=set();self.room_done=set();self.room_base=None;self.home=None;self.door=None
        self.station=None;self.table=None;self.furnace=None;self.station_tries=0
        self.station_kind=None
        self.room_ready=False;self.closed=False;self.branch_steps=0;self.branch_tries=0
        self.coal_mined=0;self.last_inventory=None
        self.cut_steps=0;self.cut_attempts=0;self.harvest_goal=None;self.harvest_pause=0
        self.connector=None;self.relocate_steps=0;self.previous_entry=None
        self.daylight_cells=set();self.deep_coal_start=None
        self.resume_after_repair=None
        self.retreat_reason=None;self.failure=None;self.note={};self.food_since=None
        self.route_goal=None;self.route_ticks=0;self.last_move=None;self.move_stall=0
        self.probe_counts={};self.seal_tries=0;self.verify_turns=0;self.phase_since=0

    def info(self):
        return dict(phase=self.phase,entry=self.entry,home=self.home,door=self.door,
                    room_cells=len(self.room_done),room_ready=self.room_ready,closed=self.closed,
                    stairs=sum(max(0,a[1]-b[1]) for a,b in zip(self.path,self.path[1:])),branch_steps=self.branch_steps,
                    coal_mined=self.coal_mined,cut_steps=self.cut_steps,cut_attempts=self.cut_attempts,
                    stone_reached=self.stone_reached,stone_level=self.stone_level,stone_mined=self.stone_mined,rock_steps=self.rock_steps,
                    torches=sorted(self.torches),retreat_reason=self.retreat_reason,
                    failure=self.failure,**self.note)

    def emit(self,e,action,reason=None):
        e.nav.note['mining_camp']=self.info()
        return e._day_action('mine_'+self.phase,reason or self.phase,action)

    def transition(self,phase,s):
        self.phase=phase;self.phase_since=s['ticks'];self.target=None;self.swings=0
        self.move_stall=0

    def observe(self,s,p,mem):
        self.note={}
        self.cooking.observe(s,mem)
        self.note['cooking']=self.cooking.info()
        self.known.update(p.get('observed',{}))
        # Opening a deeper column removes the support of old surface waypoints.
        # Never reuse those stale rim cells as a shortcut across the new trench.
        self.open={k for k in self.open if add(k,dy=-1) not in self.roof.removed_support}
        if self.last_cobblestone is not None:
            self.stone_mined+=max(0,s['cobblestone']-self.last_cobblestone)
        self.last_cobblestone=s['cobblestone']
        if self.last_inventory:
            gain=max(0,s['coal']-self.last_inventory['coal'])
            self.coal_mined+=gain
        self.last_inventory={k:s[k] for k in ('coal','torch')}
        if self.pending_torch:
            k,before,tick=self.pending_torch
            if s['torch']<before:
                self.torches.add(k);self.note['torch_confirmed']=k;self.pending_torch=None
            elif s['ticks']-tick>=48:
                self.pending_torch=None;self.failure='torch_placement_failed'
        if self.last_move:
            k,old=self.last_move
            d=math.hypot(s['x']-old[0],s['z']-old[2])
            self.move_stall=self.move_stall+1 if d<.06 else 0
            self.last_move=None

    def aim(self,s,point):
        dx,dy,dz=point[0]-s['x'],point[1]-s['y']-1.62,point[2]-s['z']
        yaw=math.degrees(math.atan2(-dx,dz));pitch=math.degrees(math.atan2(-dy,max(.001,math.hypot(dx,dz))))
        d=(yaw-s['yaw']+180)%360-180;v=pitch-s['pitch']
        if abs(d)>=40:return 'turn_right_big' if d>0 else 'turn_left_big'
        if abs(d)>=9:return 'turn_right' if d>0 else 'turn_left'
        if abs(d)>2.7:return 'fine_right' if d>0 else 'fine_left'
        if abs(v)>=12:return 'look_down' if v>0 else 'look_up'
        if abs(v)>2.7:return 'fine_down' if v>0 else 'fine_up'
        return None

    @staticmethod
    def ray_cell(s,p):
        r=p.get('ray') or {}
        if r.get('hit')!='block':return None
        yaw,pitch=math.radians(s['yaw']),math.radians(s['pitch']);d=r['distance']+.015
        return tuple(map(math.floor,(s['x']-math.sin(yaw)*math.cos(pitch)*d,
                                      s['y']+1.62-math.sin(pitch)*d,
                                      s['z']+math.cos(yaw)*math.cos(pitch)*d)))

    def clear(self,s,p,k):
        """Never swing at an unobserved or differently hit cell, or below our feet."""
        self.note['dig_target']=k
        if k[:1]+k[2:] == (cell(s)[0],cell(s)[2]) and k[1]<s['y']:
            self.failure='refuse_vertical_dig';return 'sneak'
        ray=p.get('ray') or {}
        if ray.get('hit')=='block' and ray.get('type')=='vegetation' and ray.get('distance',9)<=3:
            self.note['clear_grass_in_crosshair']=True
            return 'equip_air' if s['hand']!='air' else 'mine_hold'
        code=p.get('observed',{}).get(k)
        if code==AIR or (code is None and self.known.get(k)==AIR):
            self.roof.removed_support.add(k)
            self.open.discard(add(k,dy=1))
            return None
        if self.target!=k:self.target=k;self.target_since=s['ticks'];self.swings=0
        if s['ticks']-self.target_since>240 or self.swings>=24:
            self.failure='dig_no_progress';return 'sneak'
        if code in (7,8,9,12,10) or code==0:
            self.failure='unsafe_or_unmineable_face';return 'sneak'
        if any(p.get('observed',{}).get(add(k,*d)) in (7,8) for d in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))):
            self.failure='visible_fluid';return 'sneak'
        adjust=self.aim(s,centre(k))
        if adjust:return adjust
        hit=self.ray_cell(s,p)
        if hit!=k:
            # From below a high quarry face, a lower block in the same column
            # can hide the requested roof block. Clear only that real, visible
            # obstruction, above the work floor, then retry the original target.
            from mc_rl.privileged import BLOCK_CODES
            ray=p.get('ray') or {};actual=BLOCK_CODES.get(ray.get('type'))
            if (hit and ((hit[0],hit[2])==(k[0],k[2]) or actual==3)
                    and hit[1]>=min(k[1],round(s['y'])) and ray.get('distance',9)<=4
                    and actual in MINEABLE and not ((hit[0],hit[2])==(cell(s)[0],cell(s)[2]) and hit[1]<s['y'])):
                self.note['clear_visible_obstruction']=hit
                if actual in (5,6) and s['hand']!='wooden_pickaxe':return 'equip_pickaxe'
                if actual not in (5,6) and s['hand']!='air':return 'equip_air'
                self.swings+=1
                return 'mine_hold'
            if code not in MINEABLE:
                self.probe_counts[k]=self.probe_counts.get(k,0)+1
                if self.probe_counts[k]>12:self.failure='face_not_visible'
                return 'sneak'
            self.probe_counts[k]=self.probe_counts.get(k,0)+1
            if self.probe_counts[k]>12:self.failure='target_occluded'
            return 'fine_up' if self.probe_counts[k]%2 else 'fine_down'
        if code in (5,6) and s['hand']!='wooden_pickaxe':return 'equip_pickaxe'
        if code not in (5,6) and s['hand']!='air':return 'equip_air'
        self.swings+=1
        return 'mine_hold'

    def floor(self,s,p,k):
        floor=add(k,dy=-1);code=p.get('observed',{}).get(floor)
        if code in SOLID:return None
        adjust=self.aim(s,centre(floor))
        if adjust:return adjust
        if code in (AIR,7,8,9,0):self.failure='unsafe_floor'
        else:
            self.probe_counts[floor]=self.probe_counts.get(floor,0)+1
            if self.probe_counts[floor]>12:self.failure='unseen_floor'
        return 'sneak'

    def walk(self,s,k):
        """Only a previously excavated cell can be used as a waypoint."""
        if k not in self.open:self.failure='unconfirmed_walk';return 'sneak'
        distance=math.hypot(s['x']-k[0]-.5,s['z']-k[2]-.5)
        if distance<=.36 and abs(s['y']-k[1])<.06:return None
        point=(k[0]+.5,s['y']+1.62,k[2]+.5)
        adjust=self.aim(s,point)
        if adjust:return adjust
        if self.move_stall>12:self.failure='walk_no_progress';return 'sneak'
        self.last_move=(k,(s['x'],s['y'],s['z']))
        return 'forward_jump' if k[1]>s['y']+.4 else 'forward' if k[1]<s['y']-.4 else 'creep_forward'

    def route(self,s,goal):
        self.note['route_goal']=goal
        if self.route_destination!=goal:
            self.route_destination=goal;self.route_waypoint=None
        if self.route_waypoint is not None:
            if self.route_waypoint in self.open:
                self.note['route_waypoint']=self.route_waypoint
                action=self.walk(s,self.route_waypoint)
                if action:return action
            self.route_waypoint=None
        start=cell(s)
        if start not in self.open:
            start=min(self.open,key=lambda k:math.dist((s['x'],s['y'],s['z']),(k[0]+.5,k[1],k[2]+.5)))
            return self.walk(s,start)
        queue=deque([start]);parents={start:None}
        while queue:
            a=queue.popleft()
            if a==goal:break
            for b in sorted(self.open):
                if b not in parents and abs(a[0]-b[0])+abs(a[2]-b[2])==1 and abs(a[1]-b[1])<=1:
                    parents[b]=a;queue.append(b)
        if goal not in parents:self.failure='return_path_missing';return 'sneak'
        steps=[];k=goal
        while k!=start:steps.append(k);k=parents[k]
        self.route_waypoint=steps[-1] if steps else goal
        self.note['route_waypoint']=self.route_waypoint
        return self.walk(s,self.route_waypoint)

    def light(self,k,extra=None):
        """Conservative torch light along the excavated route; never through a wall."""
        nodes=self.open|({extra} if extra else set())
        dist={t:0 for t in self.torches if t in nodes};todo=list(dist)
        while todo:
            a=min(todo,key=lambda q:dist[q]);todo.remove(a)
            for b in nodes:
                if abs(a[0]-b[0])+abs(a[2]-b[2])==1 and abs(a[1]-b[1])<=1:
                    nd=dist[a]+1+abs(a[1]-b[1])
                    if nd<dist.get(b,99):dist[b]=nd;todo.append(b)
        return max(0,14-dist.get(k,99))

    def illuminate(self,s,k=None):
        current=cell(s);destination=k or current
        if self.light(destination,extra=k)>=9:return None
        self.note['light_lower_bound']=self.light(destination,extra=k)
        if s['torch']<1:
            self.retreat_reason='torch_reserve_exhausted'
            self.transition('home' if self.room_ready else 'safe_exit',s)
            return 'sneak'
        if self.pending_torch:return 'sneak'
        # Centre on the supporting block so the 85-degree macro places at our feet.
        a=self.walk(s,current)
        if a:return a
        self.pending_torch=(current,s['torch'],s['ticks'])
        return 'place_torch'

    def excavate_step(self,s,p,destination,descending,daylight=False):
        if abs(s['y']-round(s['y']))>.05:return 'sneak'
        if daylight:
            a=self.roof.action(self,s,p,destination)
            if a:return a
        if destination in self.open:
            a=self.route(s,destination)
            if daylight:
                self.note.update(daylight_column=destination,reported_sky=s['sky'])
                if destination not in self.daylight_cells:
                    self.failure='unverified_daylight_column';return 'sneak'
            return a
        if not daylight and (self.torches or s.get('torch',0)>0):
            a=self.illuminate(s,destination)
            if a:return a
        heights=range(self.entry[1]+3-destination[1],-1,-1) if daylight else ((2,1,0) if descending else (1,0))
        for h in heights:
            a=self.clear(s,p,add(destination,dy=h))
            if a:return a
        a=self.floor(s,p,destination)
        if a:return a
        self.open.add(destination)
        if daylight:self.daylight_cells.add(destination)
        a=self.walk(s,destination)
        if a:return a
        self.target=None;self.swings=0
        return None

    def initialize(self,s,heading=None):
        self.entry=cell(s)
        yaw=round((s['yaw'] if heading is None else heading)/90)*90
        self.direction=(-round(math.sin(math.radians(yaw))),0,round(math.cos(math.radians(yaw))))
        self.right=(self.direction[2],0,-self.direction[0])
        self.path=[self.entry];self.open.add(self.entry)
        self.daylight_cells.add(self.entry)
        self.cut_steps=0;self.harvest_goal=None
        self.cut_pending=None;self.rock_steps=0;self.stone_reached=False;self.stone_level=None
        self.workface_stone_start=self.stone_mined
        self.roof=DaylightRoof()
        self.trench=LayeredTrench();self.route_waypoint=None;self.route_destination=None

    def local(self,u,v=0,dy=0,base=None):
        base=self.room_base if base is None else base
        return tuple(base[j]+u*self.direction[j]+v*self.right[j]+(dy if j==1 else 0) for j in range(3))

    def room_step(self,s,p):
        if self.room_base is None:
            self.room_base=self.path[-1]
            # A one-cell buffer separates the room from the continuing stairs.
            self.connector=self.local(0,1)
            self.room={self.local(u,v) for u in range(3) for v in range(2,5)}
            self.home=self.local(1,3);self.door=self.local(0,2)
        if self.connector not in self.open:
            a=self.route(s,self.room_base)
            if a:return a
            a=self.excavate_step(s,p,self.connector,False)
            if a:return a
            return 'sneak'
        remaining=self.room-self.room_done
        if not remaining:return None
        options=[(math.dist(k,cell(s)),k,n) for k in remaining for n in self.open
                 if k[1]==n[1] and abs(k[0]-n[0])+abs(k[2]-n[2])==1]
        if not options:self.failure='room_frontier_missing';return 'sneak'
        _,goal,stand=min(options)
        # Keep the target fixed while breaking its two vertical blocks.
        if self.pending and self.pending in remaining:
            goal=self.pending
            stand=min((n for n in self.open if n[1]==goal[1] and abs(n[0]-goal[0])+abs(n[2]-goal[2])==1),key=lambda n:math.dist(n,cell(s)))
        self.pending=goal
        if goal in self.open:
            a=self.route(s,goal)
            if a:return a
            self.room_done.add(goal);self.pending=None
            return 'sneak'
        a=self.route(s,stand)
        if a:return a
        a=self.excavate_step(s,p,goal,False)
        if a:return a
        self.room_done.add(goal);self.pending=None
        return 'sneak'

    def station_action(self,s,p,mem,kind):
        # Only ordinary table/furnace placement, with inventory feedback.
        field='crafting_table' if kind=='table' else 'furnace'
        existing=self.table if kind=='table' else self.furnace
        if existing and self.known.get(existing) in (10,12):
            self.open.discard(existing)
            return None
        offset=s.get('table_offset' if kind=='table' else 'furnace_offset')
        near=s.get('table_near' if kind=='table' else 'furnace_near',0)
        if offset and near:
            estimate=tuple(math.floor(s[k]+d) for k,d in zip('xyz',offset))
            if kind=='table':self.table=estimate
            else:self.furnace=estimate
            self.open.discard(estimate)
            return None
        if not s[field]:
            if kind=='table':
                if s['planks']>=4:return 'craft_table'
                if s['log']>=1:return 'craft_planks'
            self.failure='missing_'+field;return 'sneak'
        if self.station_kind!=kind:
            self.station_kind=kind;self.station_tries=0
        if self.station_tries>=8:self.failure='station_placement_failed';return 'sneak'
        # The floor-click macro reaches ~1.36 blocks at pitch 50. Avoid torches,
        # the doorway, the player, other stations, and cells outside the room.
        forward=self.direction if kind=='table' else tuple(-v for v in self.direction)
        options=[]
        for v in (forward,self.right,tuple(-x for x in forward),tuple(-x for x in self.right)):
            k=(math.floor(s['x']+v[0]*1.36),round(s['y']),math.floor(s['z']+v[2]*1.36))
            if (k in self.room and k not in self.torches and k!=self.door
                    and self.known.get(k,AIR)==AIR and self.known.get(add(k,dy=-1)) in SOLID):
                options.append((k,v))
        if not options:self.failure='no_free_station_cell';return 'sneak'
        chosen,side=options[min(self.station_tries//2,len(options)-1)]
        self.note['station_target']=chosen
        adjust=self.aim(s,(s['x']+side[0]*2,s['y']+1.62,s['z']+side[2]*2))
        if adjust:return adjust
        self.station_tries+=1
        return 'place_table' if kind=='table' else 'place_furnace'

    def make_light(self,s,p,mem):
        # Torch craft is a standard personal recipe; no furnace or extra smelt.
        if s['coal']>=1:
            if s['stick']<1:
                if s['planks']>=2:return 'craft_stick'
                if s['log']>=1:return 'craft_planks'
                self.failure='no_wood_for_torches';return 'sneak'
            return 'craft_torch'
        if s['torch']<1:self.failure='no_coal_for_torches';return 'sneak'
        return None

    def shell(self):
        required=set()
        for k in self.room:
            required.add(add(k,dy=-1));required.add(add(k,dy=2))
            for dx,dz in ((1,0),(-1,0),(0,1),(0,-1)):
                q=add(k,dx=dx,dz=dz)
                if q not in self.room and q!=self.connector:
                    required.update((q,add(q,dy=1)))
        return required

    def act(self,e,s,p,mem,tracker):
        self.observe(s,p,mem)
        e.focus='mining_camp'
        # Match the original full-day scheduler's executed-placement bookkeeping.
        placements=getattr(tracker,'events',{}).get('table_placed',0)
        if placements!=e.table_placements:
            e._reset_workbench(placements);e.place_tries=0
            self.preparation.pack_since=None
        if (s['ticks']>=self.night_tick and not self.room_ready and self.phase!='emergency'
                and self.coal_mined<1 and s['coal']<1 and s['torch']<1):
            self.failure=None;self.retreat_reason='night_without_coal'
            self.transition('emergency',s)
        if self.phase=='emergency':
            return self.emergency.action(self,e,s,p,tracker)
        if self.failure and self.phase=='daylight_cut' and self.failure in (
                'dig_no_progress','target_occluded','face_not_visible','unsafe_floor',
                'unseen_floor','visible_fluid','unsafe_or_unmineable_face'):
            self.retreat_reason=self.failure;self.failure=None
            self.transition('surface_return',s)
        if self.failure and self.phase not in ('home','close','wait','failed','safe_exit'):
            self.retreat_reason=self.failure
            self.transition('home' if self.room_ready else 'safe_exit' if self.entry else 'failed',s)
        if self.phase=='failed':
            return self.emit(e,'sneak','diagnostic_stop_'+str(self.failure))
        if self.phase=='safe_exit':
            a=self.route(s,self.entry)
            if a:return self.emit(e,a,'abort_and_return_to_surface')
            self.failure=self.failure or self.retreat_reason;self.transition('failed',s)
            return self.emit(e,'sneak','safe_surface_stop')
        if (s['wooden_pickaxe']<1 and self.phase not in ('supplies','food','site','relocate','surface_return','safe_exit','failed','home','close','wait','repair','surface_repair')):
            if self.room_ready:
                self.resume_after_repair=self.phase;self.transition('repair',s)
            else:
                self.resume_after_repair=self.phase;self.transition('surface_repair',s)
                return self.emit(e,'sneak','return_to_surface_for_new_pickaxe')
        if self.phase=='surface_repair':
            a=self.route(s,self.entry)
            if a:return self.emit(e,a,'return_to_surface_for_new_pickaxe')
            if s['wooden_pickaxe']<1:
                return e._day_tools(s,p,tracker,initial_reserve=False)
            pack=e._pack_table(s,p)
            if pack is None:pack=self.pack_startup_table(e,s,p)
            if pack:return pack
            self.transition(self.resume_after_repair or 'daylight_cut',s)
            return self.emit(e,'sneak','surface_pickaxe_replacement_confirmed')
        if self.phase=='repair':
            a=self.route(s,self.home)
            if a:return self.emit(e,a,'return_to_workbench_for_new_pickaxe')
            if s['wooden_pickaxe']>=1:
                self.transition(self.resume_after_repair or 'branch',s)
                return self.emit(e,'sneak','replacement_pickaxe_confirmed')
            wanted=5 if s['stick']<2 else 3
            if s['planks']<wanted:
                if s['log']<1:
                    self.failure='wood_for_pickaxe_exhausted';self.transition('home',s)
                    return self.emit(e,'sneak','no_material_to_replace_tool')
                return self.emit(e,'craft_planks','prepare_replacement_pickaxe')
            return self.emit(e,'craft_stick' if s['stick']<2 else 'craft_pickaxe','replace_worn_wooden_pickaxe')
        if self.phase=='supplies':
            prep=self.preparation;prep.observe(s,p)
            self.note['preparation']=prep.info(s)
            if s['wooden_sword']<1 or s['wooden_pickaxe']<1:
                if not prep.collection_done:
                    ready=prep.ready(s)
                    self.note['preparation']=prep.info(s)
                    if not ready:
                        return self.emit(e,e.chop_toward(s,p),'collect_extended_recipe_stock')
                return e._day_tools(s,p,tracker,initial_reserve=False)
            pack=e._pack_table(s,p)
            if pack is None:pack=self.pack_startup_table(e,s,p)
            if pack:return pack
            self.transition('food',s);self.food_since=s['ticks']
        if self.phase=='food':
            if s['meat']>=4:
                e._end_encounter();self.transition('site',s)
            else:
                encounter=e._route_encounter(s,p)
                if encounter:return encounter
                return self.emit(e,e.nav.scout(s,p),'food_before_mining')
        if s['food']<16 and s['meat']:
            return self.emit(e,e.eat(s),'eat_before_work')
        if self.phase=='site':
            if abs(s['y']-round(s['y']))>.05:return self.emit(e,'sneak','wait_for_stable_ground')
            ground_key=add(cell(s),dy=-1)
            ground=p.get('observed',{}).get(ground_key,self.known.get(ground_key))
            if ground is None:return self.emit(e,self.aim(s,centre(add(cell(s),dy=-1))) or 'sneak','inspect_entry_ground')
            if ground in (4,5) and s['sky']>.5 and s['y']<=120 and not e._flood_risk(p) and not e._near_bank(s):
                rocks=[k for k,code in self.known.items() if code in (5,6)
                       and abs(k[1]-s['y'])<=2 and .8<=math.hypot(k[0]+.5-s['x'],k[2]+.5-s['z'])<=7]
                rock=min(rocks,key=lambda k:math.dist(k,cell(s))) if rocks else None
                heading=math.degrees(math.atan2(s['x']-rock[0]-.5,rock[2]+.5-s['z'])) if rock else None
                self.initialize(s,heading);self.transition('daylight_cut',s)
                self.note['visible_rock_bearing']=rock
            else:return self.emit(e,e.nav.scout(s,p),'find_dry_mine_entry')
        if self.phase=='daylight_cut':
            if s['coal']>=4 or (s['ticks']>=NIGHT_TICK and s['coal']>=1):
                self.trench.adopt_path(self)
                self.transition('first_light',s)
            else:
                return self.emit(e,self.trench.action(self,s,p),'excavate_complete_row_before_descending')
        if self.phase=='surface_return':
            a=self.route(s,self.entry)
            if a:return self.emit(e,a,'return_along_shallow_stair')
            self.cut_attempts+=1
            self.previous_entry=self.entry;self.relocate_steps=0;self.transition('relocate',s)
        if self.phase=='relocate':
            if math.dist((s['x'],s['z']),(self.previous_entry[0]+.5,self.previous_entry[2]+.5))>=8:
                self.open=set();self.path=[];self.transition('site',s)
                return self.emit(e,'sneak','new_shallow_workface')
            return self.emit(e,e.nav.scout(s,p),'relocate_shallow_cut')
        if self.phase=='first_light':
            a=self.make_light(s,p,mem)
            if a:return self.emit(e,a,'craft_torches_from_mined_coal')
            self.transition('camp_descent',s)
        if self.phase=='camp_descent':
            last=self.path[-1]
            if self.entry[1]-last[1]<3:
                destination=tuple(last[j]+self.direction[j]-(1 if j==1 else 0) for j in range(3))
                if destination not in self.open:
                    a=self.route(s,last)
                    if a:return self.emit(e,a,'return_to_camp_stair_face')
                a=self.excavate_step(s,p,destination,True)
                if a:return self.emit(e,a,'torch_before_underground_camp')
                self.path.append(destination)
                return self.emit(e,'sneak','camp_level_reached')
            self.transition('room',s)
        if self.phase=='room':
            a=self.room_step(s,p)
            if a:return self.emit(e,a,'excavate_3x3_room')
            a=self.route(s,self.home)
            if a:return self.emit(e,a,'stand_in_workroom')
            a=self.illuminate(s)
            if a:return self.emit(e,a,'light_workroom')
            self.transition('verify_room',s)
        if self.phase=='room_stations':
            for kind in ('table','furnace'):
                if kind=='furnace' and s['furnace']<1 and self.furnace is None and not s.get('furnace_near',0):
                    if s['cobblestone']<8:
                        self.failure='not_enough_cobblestone_for_furnace';return self.emit(e,'sneak')
                    return self.emit(e,'craft_furnace','craft_room_furnace')
                a=self.station_action(s,p,mem,kind)
                if a:return self.emit(e,a,'place_workroom_'+kind)
            self.room_ready=True;self.transition('cook',s)
        if self.phase=='cook':
            a=self.cooking.action(self,e,s)
            if a:return self.emit(e,a,'cook_real_meat_and_eat_when_hungry')
            self.transition('lit_stairs',s)
        if self.phase=='verify_room':
            missing=[k for k in self.shell() if self.known.get(k) not in SOLID]
            if missing:
                self.verify_turns+=1
                if self.verify_turns>100:self.failure='room_shell_not_confirmed';return self.emit(e,'sneak')
                return self.emit(e,self.aim(s,centre(min(missing,key=lambda k:math.dist(k,cell(s))))) or 'turn_right','inspect_room_shell')
            self.transition('room_stations',s)
        if self.room_ready and (s['ticks']>=NIGHT_TICK or s['life']<=8) and self.phase not in ('home','close','wait'):
            self.retreat_reason='night_or_low_health';self.transition('home',s)
        if self.phase=='lit_stairs':
            if self.entry[1]-self.path[-1][1]>=6:
                self.deep_coal_start=self.coal_mined
                self.transition('branch',s)
            else:
                last=self.path[-1];destination=tuple(last[j]+self.direction[j]-(1 if j==1 else 0) for j in range(3))
                if destination not in self.open:
                    a=self.route(s,last)
                    if a:return self.emit(e,a,'return_to_stair_face')
                a=self.excavate_step(s,p,destination,True)
                if a:return self.emit(e,a,'lit_stair_descent')
                self.path.append(destination)
                return self.emit(e,'sneak','lit_step_confirmed')
        if self.phase=='branch':
            if self.branch_steps>=10 or self.coal_mined-(self.deep_coal_start or 0)>=4:
                self.retreat_reason='branch_budget' if self.branch_steps>=10 else 'coal_target_met'
                self.transition('home',s)
            else:
                last=self.path[-1]
                destination=tuple(last[j]+self.direction[j] for j in range(3))
                if destination not in self.open:
                    a=self.route(s,last)
                    if a:return self.emit(e,a,'return_to_branch_face')
                a=self.excavate_step(s,p,destination,False)
                if a:return self.emit(e,a,'horizontal_branch_10_block_limit')
                self.path.append(destination);self.branch_steps+=1
                return self.emit(e,'sneak','branch_step_confirmed')
        if self.phase=='home':
            if not self.home:
                self.transition('failed',s);return self.emit(e,'sneak','no_verified_camp')
            a=self.route(s,self.home)
            if a:return self.emit(e,a,'return_to_remembered_camp')
            if s['ticks']<NIGHT_TICK and self.retreat_reason=='branch_budget':
                # Reuse the lit staircase and create a perpendicular short branch;
                # a new surface shaft would waste daylight and the established camp.
                self.branch_tries+=1;self.branch_steps=0
                self.direction,self.right=self.right,tuple(-v for v in self.direction)
                self.transition('lit_stairs',s)
                return self.emit(e,'sneak','retry_branch_from_known_stair')
            self.transition('close',s)
        if self.phase=='close':
            stands=[k for k in self.room & self.open if abs(k[0]-self.door[0])+abs(k[2]-self.door[2])==1]
            if not stands:
                self.failure='no_free_door_stand';self.transition('failed',s)
                return self.emit(e,'sneak','cannot_reach_door_from_inside')
            stand=min(stands,key=lambda k:math.dist(k,cell(s)))
            a=self.route(s,stand)
            if a:return self.emit(e,a,'stand_clear_of_door_and_stations')
            a=self.seal_door(s,p)
            if a:return self.emit(e,a,'seal_two_block_mine_door')
            self.open.discard(self.door)
            self.closed=True;self.transition('wait',s)
        if self.phase=='wait':
            meal=self.cooking.meal(s)
            if meal:return self.emit(e,meal,'eat_cooked_meat_in_closed_workroom')
            if self.light(self.home)<9:
                a=self.illuminate(s)
                if a:return self.emit(e,a,'maintain_camp_light')
            return self.emit(e,'sneak','lit_closed_camp_wait')
        return self.emit(e,'sneak','phase_transition')

    def pack_startup_table(self,e,s,p):
        """Spend at most ten seconds aiming at and recovering the actual workbench."""
        prep=self.preparation
        if s['crafting_table']:
            prep.table_carried=True;return None
        if not e.table_placements:return None
        if prep.pack_since is None:prep.pack_since=s['ticks']
        if s['ticks']-prep.pack_since>=200:return None
        drops=[d for d in p.get('entities',[]) if d['name']=='crafting_table'
               and abs(d['dy'])<=1.5 and math.hypot(d['dx'],d['dz'])<=4]
        if drops:
            d=min(drops,key=lambda d:math.hypot(d['dx'],d['dz']))
            target=tuple(s[k]+d['d'+k] for k in 'xyz')
            a=e.nav.plan(s,'pickup',target,.65) if e.nav.terrain is not None else None
            if a and a!='arrived':return self.emit(e,a,'recover_startup_workbench_drop')
            return self.emit(e,'sneak','confirm_startup_workbench_pickup')
        offset=s.get('table_offset')
        if not offset or not s.get('table_near'):return None
        target=tuple(s[k]+v for k,v in zip('xyz',offset))
        a=self.aim(s,target)
        if a:return self.emit(e,a,'aim_at_startup_workbench')
        ray=p.get('ray') or {}
        if ray.get('type')=='crafting_table' and ray.get('distance',9)<=4:
            return self.emit(e,'equip_air' if s['hand']!='air' else 'chop','recover_startup_workbench')
        return None

    def daylight_ore(self,s,p):
        if self.harvest_pause>s['ticks']:return 'sneak'
        if self.harvest_goal is None:
            candidates=[]
            foot=round(s['y'])
            for k,code in p.get('observed',{}).items():
                q=(k[0],foot,k[2])
                if code!=6 or not foot<=k[1]<=foot+2 or q in self.open:continue
                if math.hypot(k[0]+.5-s['x'],k[2]+.5-s['z'])>2.5:continue
                neighbors=[n for n in self.open if n[1]==foot and abs(n[0]-q[0])+abs(n[2]-q[2])==1]
                if neighbors:candidates.append((math.dist(k,cell(s)),q))
            if candidates:self.harvest_goal=min(candidates)[1]
        if self.harvest_goal is None:return None
        goal=self.harvest_goal
        if goal not in self.open and self.roof.target is None:
            stand=min((n for n in self.open if n[1]==goal[1] and abs(n[0]-goal[0])+abs(n[2]-goal[2])==1),key=lambda n:math.dist(n,cell(s)))
            a=self.route(s,stand)
            if a:return a
        a=self.excavate_step(s,p,goal,False,daylight=True)
        if a:return a
        self.harvest_goal=None;self.harvest_pause=s['ticks']+16
        return 'sneak'

    def clear_station(self,s,p,k,kind):
        code=p.get('observed',{}).get(k)
        adjust=self.aim(s,centre(k))
        if adjust:return adjust
        if code==AIR:
            return self.walk(s,cell(s)) or 'creep_forward'
        if self.ray_cell(s,p)!=k:return 'fine_up'
        if kind=='furnace' and s['hand']!='wooden_pickaxe':return 'equip_pickaxe'
        if kind=='table' and s['hand']!='air':return 'equip_air'
        return 'mine_hold'

    def seal_door(self,s,p):
        for k in (self.door,add(self.door,dy=1)):
            if p.get('observed',{}).get(k) in SOLID:continue
            if self.seal_tries>20:self.failure='door_not_closed';return 'sneak'
            # Click the top face of the supporting floor / lower door block.
            point=(k[0]+.5,k[1]-.01,k[2]+.5)
            adjust=self.aim(s,point)
            if adjust:return adjust
            if s['dirt']+s['cobblestone']<1:self.failure='no_door_material';return 'sneak'
            self.seal_tries+=1
            return 'place_block'
        return None
