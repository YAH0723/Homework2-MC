"""Student-side workshop. All coordinates are relative to our own shaft.
The only evidence available for an opening is the normal student observation.
"""
import math
import numpy as np
from collections import Counter
from mc_rl.macros import _cam, MACRO_INDEX
from cap_review import sky_gap

SIDES=((0,1),(-1,0),(0,-1),(1,0))
CELLS=[(x,h,z) for x,z in SIDES+((-1,1),(-1,-1),(1,-1),(1,1)) for h in (1,0)]
SCAN=[(yaw,pitch) for yaw in (0,90,180,-90) for pitch in (32,-49)]

def exterior(rgb):
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    sky=((b>r+14)&(b>g+5)&(b>90))|((r>213)&(g>213)&(b>213))
    leaves=(g>r+9)&(g>b+14)&(g>50)
    return bool((sky|leaves).sum()>=10)

def aim(s,x,h,z):
    dx=x+.5-s['x']%1
    dz=z+.5-s['z']%1
    return math.degrees(math.atan2(-dx,dz)),math.degrees(math.atan2(1.62-h,math.hypot(dx,dz)))

def turn(s,yaw,pitch):
    return {'camera':_cam(pitch-s['pitch'],(yaw-s['yaw']+180)%360-180,8)}

def center_heading(s,tries):
    # The 8-tick sneak pulse plus braking moves about .514 blocks. Solve
    # for a legal landing, including diagonal moves, with a two-pulse horizon.
    x,z=s['x']%1,s['z']%1
    def err(a,b):return max(abs(a%1-.5),abs(b%1-.5))
    if err(x,z)<=.200001:return
    options=[]
    for angle in range(0,360,5):
        rad=math.radians(angle)
        xx,zz=x-.514*math.sin(rad),z+.514*math.cos(rad)
        options.append((err(xx,zz),angle,xx,zz))
    best=min(options)
    if best[0]<.177 and not tries:return best[1]
    if best[0]<.195 and tries%3!=2:return best[1]
    def cost(q):
        e,a,h,k=q
        # Leave a margin for inertia and small collisions on pulse two.
        return min(err(h+dx-x,k+dz-z) for _,_,dx,dz in options)+e*.08
    return sorted(options,key=cost)[min(tries*3,36)][1]

class Camp:
    def __init__(self):
        self.cmd=self.op=None
        self.started=False
        self.fuel=[]
        self.stage='day'
        self.reset()
    def reset(self):
        self.stage='shaft'
        self.origin=None
        self.depth=self.face=self.cell=self.checks=0
        self.spare=None
        self.needed=3
        self.centers=0
        self.floor_checks=0
        self.seeking=False
        self.seen_floor=False
        self.approved_floor=False
        self.fails=self.caps=self.gaps=0
        self.placed=set()
        self.tries=Counter()
        self.closed=False
        self.stop=''
    def act(self,op,why,cmd=None):
        self.cmd=cmd
        self.op=op
        return op,why
    def wait(self,why):
        return self.act('sneak',why)
    def finish(self,why):
        self.stage='rest'
        self.stop=why
        return self.wait('camp_'+why)
    def observe(self,s,r,m,reason):
        if not self.started:return
        if reason=='camp_dig':
            self.fails=self.fails+1 if r['y']>=s['y']-.2 else 0
        elif reason=='camp_cap':
            self.caps+=1
            if r['sealed']>s['sealed']:
                self.stage='verify'
                self.checks=0
        elif reason=='camp_cut':
            self.cell+=1
        elif reason.startswith('camp_place_'):
            item=reason[len('camp_place_'):]
            if r[item]<s[item]:self.placed.add(item)
        elif m=='smelt_meat' and r['cooked']>s['cooked']:
            spent={k:int(s[k]-r[k]) for k in ('coal','log','planks','stick','wooden_pickaxe','wooden_sword','crafting_table') if s[k]>r[k]}
            self.fuel.append(spent)
    def deepen(self):
        self.gaps+=1
        self.stage='shaft'
        self.needed=self.depth+1
        self.face=self.caps=0
        self.closed=False
    def next(self,b,s,obs):
        self.started=True
        if self.origin is None:self.origin=s['y']
        self.depth=round(self.origin-s['y'],2)
        img=obs['pov']
        if self.stage=='rest':return self.wait('camp_'+self.stop)
        if self.stage=='shaft':
            if abs(s['y']-round(s['y']))>.05 or not b.stable:return self.wait('camp_settle')
            if self.depth<self.needed-.05:
                if self.fails>=5 or self.depth>=12:return self.finish('unsafe_floor')
                if s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe':return self.act('equip_pickaxe','camp_pick')
                if not self.approved_floor and not (s['dirt'] or s['cobblestone'] or s['wooden_pickaxe']) and self.depth<.5 and self.floor_checks<10:
                    # Sand cannot be placed in this task. Search for grass before committing.
                    if not self.seen_floor:
                        self.seen_floor=True
                        return self.act('sneak','camp_floor',[turn(s,s['yaw'],85),{}])
                    if not self.seeking:
                        r,g,v=img[60:72,59:69].astype(int).transpose(2,0,1)
                        grass=((g>r+4)&(g>v+8)).mean()
                        soil=((r>g+12)&(g>v+4)&(r<174)).mean()
                        if grass<.24 and soil<.42:
                            self.seeking=True
                            return self.act('sneak','camp_find_grass',[turn(s,s['yaw'],8),{}])
                        self.approved_floor=True
                    if self.seeking:
                        self.floor_checks+=1
                        r,g,v=img[65:90,49:79].astype(int).transpose(2,0,1)
                        green=((g>r+4)&(g>v+8)).mean()
                        if green>.075 and not (b.drop or b.wet or b.deep):
                            self.seen_floor=self.seeking=False
                            self.origin=None
                            return self.act('forward','camp_grass_walk',[{'forward':1},{}])
                        return self.act('turn_right_big','camp_grass_scan')
                if self.depth<.5 and self.centers<6:
                    yaw=center_heading(s,self.centers)
                    if yaw is not None:
                        self.centers+=1
                        return self.act('sneak','camp_center',[turn(s,yaw,0),{'sneak':1,'forward':1},{}])
                # Stop on each landing. Without a pick, continuous attack is required for stone.
                swings=4 if s['wooden_pickaxe'] or self.fails<2 else 20
                return self.act('dig_down','camp_dig',[turn(s,0,89)]+[{'attack':1}]*swings+[{},{}])
            self.stage='scan'
            self.face=0
        if self.stage=='scan':
            if self.face and exterior(img[49:80,48:80]):
                self.deepen()
                return self.wait('camp_side_gap')
            if self.face<len(SCAN):
                yaw,pitch=SCAN[self.face]
                self.face+=1
                return self.act('turn_right','camp_scan',[turn(s,yaw,pitch),{}])
            self.stage='cap'
        if self.stage=='cap':
            if self.caps>=8 or not (s['dirt'] or s['cobblestone']):
                if not (s['dirt'] or s['cobblestone'] or s['wooden_pickaxe']) and self.depth>=4:
                    # Try the surrounding soil without opening the upper shaft.
                    if self.tries['soil']<4:
                        yaw=90*self.tries['soil']
                        self.tries['soil']+=1
                        return self.act('chop','camp_soil',[turn(s,yaw,12),{}]+[{'attack':1}]*4+[{}])
                    return self.finish('no_support')
                self.deepen()
                return self.wait('camp_need_support')
            return self.act('seal_above','camp_cap')
        if self.stage=='verify':
            if s['sky'] or sky_gap(img,s['pitch']) or exterior(img):
                self.deepen()
                return self.wait('camp_roof_gap')
            self.checks+=1
            if self.checks<2:return self.wait('camp_verify')
            self.closed=True
            self.stage='room'
            if b.intent!='workshop':return self.wait('camp_hold')
        if self.stage=='room':
            if s['sky'] or exterior(img):
                self.deepen()
                self.cell=0
                return self.wait('camp_breach')
            if self.cell<len(CELLS):
                if s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe':return self.act('equip_pickaxe','camp_pick')
                x,h,z=CELLS[self.cell]
                yaw,pitch=aim(s,x,h+.48,z)
                swings=4 if s['wooden_pickaxe'] else 20
                return self.act('chop','camp_cut',[turn(s,yaw,pitch),{}]+[{'attack':1}]*swings+[{}])
            self.stage='furnish'
            return self.wait('camp_room_ready')
        from repairs import supply
        extra=supply(self,b,s,obs)
        if extra:return extra
        return self.furnish(s,obs['mask'])
    def furnish(self,s,mask):
        def recipe(op):
            self.tries[op]+=1
            if self.tries[op]>(32 if op=='smelt_meat' else 5) or not mask[MACRO_INDEX[op]]:return self.finish('missing_'+op)
            return self.act(op,'camp_'+op)
        def put(item,x,z,op):
            yaw,pitch=aim(s,x,0,z)
            if abs((s['yaw']-yaw+180)%360-180)>2 or abs(s['pitch']-pitch)>2:
                return self.act('turn_right','camp_aim_'+item,[turn(s,yaw,pitch),{}])
            self.tries[item]+=1
            if self.tries[item]>3:return self.finish('blocked_'+item)
            return self.act(op,'camp_place_'+item,[{'place':item},{}])
        # Avoid relying on a stale "nearby" memory from the surface.
        if 'crafting_table' not in self.placed:
            if s['crafting_table']:return put('crafting_table',-1,1,'place_table')
            return recipe('craft_table' if s['planks']>=4 else 'craft_planks')
        if 'furnace' not in self.placed and (s['furnace'] or s['cobblestone']>=8):
            if s['furnace']:return put('furnace',0,1,'place_furnace')
            return recipe('craft_furnace')
        if 'torch' not in self.placed:
            if s['torch']:return put('torch',1,-1,'place_torch')
            if s['coal']:
                if s['stick']:return recipe('craft_torch')
                return recipe('craft_stick' if s['planks']>=2 else 'craft_planks')
        if 'furnace' not in self.placed:return self.finish('short_stone')
        if s['raw_meat']:
            # nearbySmelt exposes the output, not the fuel slot. Never spend
            # the last coal before lighting. Log actual inventory deltas.
            # Equip swaps the selected slot in MineRL. Move a wooden tool
            # out of the first slot before submitting any cooking request.
            if s['hand'] in ('wooden_pickaxe','wooden_sword'):
                self.tries['stow']+=1
                if self.tries['stow']>2:return self.finish('tool_in_hand')
                return self.act('equip_pickaxe' if s['hand']=='wooden_pickaxe' else 'equip_meat','camp_stow')
            return recipe('smelt_meat')
        return self.finish('ready')
