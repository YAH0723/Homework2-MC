"""Causal option inputs. No world seed, policy reason, action scores or future deltas."""
import math
from landmarks import landscape,wrap
from collections import deque
TURN=('turn_left','turn_right','turn_left_big','turn_right_big')
WALK=('forward','forward_jump')
LOOK=('look_up','look_down','look_level')
MOVES=TURN+WALK+LOOK
ACT=dict(recall=TURN+WALK+('look_level',),walk=WALK,
    hunt=TURN+WALK+LOOK+('attack','equip_sword','back'),survey=TURN+WALK+('look_level',),
    pitch=LOOK,work=('craft_planks','craft_table','place_table','craft_furnace','place_furnace','equip_pickaxe','smelt_meat'))
CONF=dict(recall=.90,walk=.92,hunt=.91,survey=.95,pitch=.94,work=.92)
CHASE={'aim','pursue','strike','draw_sword','refine','close_gap','face_path','bird_aim','follow_hit','reposition'}
TRAVEL=('forest_walk','explore_walk','land_walk')
MEMORY={'remember_turn':'tree','remember_tree':'tree','remember_animal':'animal'}
SEARCH=('wall_search','hunt_and_wall')
def hot(k,choices):return [float(x==k) for x in choices]
def norm(x):return min(1.,max(-1.,float(x)))
def terrain(img):
    sand,land=landscape(img)
    return [sand/3000,land]
class Trail:
    def __init__(self):
        self.prev=deque(maxlen=7);self.block=0;self.field=0;self.motion=0.
    def step(self,s,b,m):
        dist=math.hypot(b['x']-s['x'],b['z']-s['z'])
        self.motion=dist
        if m in WALK:self.block=self.block+1 if dist<.37 and b['y']<s['y']+.25 else 0
        if m in WALK+('sprint_jump',):self.field=self.field+1 if dist<.25 else 0
        elif dist>.55:self.field=0
        self.prev.append(m)
    def last(self):return self.prev[-1] if self.prev else ''
    def indicators(self):return [int(self.block>0),int(self.field>0),min(1,self.motion)]
def recall(s,k,target,h,img):
    dx=target['x']-s['x'];dz=target['z']-s['z']
    a=wrap(math.degrees(math.atan2(-dx,dz))-s['yaw'])
    return [a/45,abs(a)/45,math.hypot(dx,dz)/10,int(k=='tree'),s['pitch']/45,abs(s['pitch'])/45]+h.indicators()+terrain(img)
def walk(s,route,h,img):
    return hot(route,TRAVEL)+h.indicators()+terrain(img)+[s['dy'],s['pitch']/30]+hot(h.last(),WALK)
def hunt(s,animal,cue,h):
    score,col,row,d=animal
    u=(4*col+2-63.5)/15;v=(4*row+2-63.5)/15
    return [u,v,abs(u),abs(v),d/5,score,s['pitch']/45,s['hand']=='wooden_sword',s['dy'],
        int(h.last()=='attack'),int(list(h.prev)[-2:]==['attack','attack'])]+hot(cue,('pink','coat','bird'))+h.indicators()
def survey(s,h):
    z=list(h.prev);run=0
    for x in z[::-1]:
        if x!='turn_right_big':break
        run+=1
    return [s['pitch']/30,abs(s['pitch'])/30,run/6,z.count('turn_right_big')/6]+h.indicators()+sum([hot(a,MOVES) for a in ((['']*3+z)[-3:])],[])
def pitch(s,mode,h):
    seq=list(h.prev);p=s['pitch']/60.
    return [p,abs(p),int(mode=='stairs'),s['dy'],seq.count('chop')/3,seq.count('look_down')/4]+sum([hot(a,LOOK+('chop','sneak','forward')) for a in ((['']*4+seq)[-4:])],[])
def work(s,placed):
    return [min(2,s['planks']/4),min(2,s['log']),s['crafting_table'],s['furnace'],min(2,s['cobblestone']/8),
          min(1,s['raw_meat']),int(s['hand']=='wooden_pickaxe'),int('crafting_table' in placed),
          int('furnace' in placed),s['table_near'],s['furnace_near']]
