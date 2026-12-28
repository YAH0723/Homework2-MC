"""Causal student memory. Advance once per completed macro, not per repeated tick."""
from collections import deque
import math
import numpy as np

MOVES = frozenset(('forward','forward_jump','sprint_jump','back'))
HITS = frozenset(('attack','chop'))
ITEMS = ('log','planks','stick','crafting_table','wooden_pickaxe','wooden_sword',
         'dirt','cobblestone','meat','coal','torch','furnace')
BASE_HISTORY_DIM = 4 * (33 + 4) + 12
HISTORY_DIM = BASE_HISTORY_DIM + 18
LEGACY = 67
NAMES = ('failed_moves','last_move_failed','last_move_dist','alternating_turns',
         'yaw_total','yaw_net','pitch_total','horizontal_net','horizontal_total',
         'hit_no_loot','no_observed_progress','last_useful_change')
def horizontal(a,b):
    return math.hypot(b['x']-a['x'],b['z']-a['z'])

def movement_failed(a,b):
    return horizontal(a,b)<.15 and abs(b['y']-a['y'])<.25

def loot(a,b):
    return any(b.get(k,0)>a.get(k,0) for k in ITEMS)

class OutcomeHistory:
    def __init__(self):
        from mc_rl.cycle_memory import CycleMemory, NAMES as CYCLE_NAMES
        assert len(CYCLE_NAMES)==HISTORY_DIM-BASE_HISTORY_DIM
        self.cycle=CycleMemory()
        self.recent=deque(maxlen=8)
        self.failed=self.last_failed=self.last_dist=self.flips=self.dry=self.idle=0
        self.prev_yaw=0

    def update(self,macro,a,b):
        from mc_rl.macros import MACRO_INDEX
        dx=b['x']-a['x']; dz=b['z']-a['z']; dist=math.hypot(dx,dz)
        yaw=(b['yaw']-a['yaw']+180)%360-180
        pitch=b['pitch']-a['pitch']
        if macro in MOVES:
            self.last_failed=int(movement_failed(a,b))
            self.last_dist=dist
            self.failed=self.failed+1 if self.last_failed else 0
        elif dist>=.5:
            self.failed=self.last_failed=0
        turn=yaw if macro.startswith('turn_') and dist<.15 else 0
        self.flips=self.flips+1 if turn*self.prev_yaw<0 else 0
        self.prev_yaw=turn
        gain=loot(a,b)
        self.dry=self.dry+1 if macro in HITS and not gain else 0
        change=(gain or b.get('food',0)>a.get('food',0) or b.get('air',0)>a.get('air',0)
                or b.get('hand')!=a.get('hand') or
                (macro.startswith('place_') or macro=='seal_above') and
                any(b.get(k,0)<a.get(k,0) for k in ITEMS))
        progress=change or dist>=.5 or (macro=='dig_down' and b['y']<=a['y']-.75)
        self.idle=0 if progress else self.idle+1
        self.cycle.update(macro,a,b)
        self.recent.append((MACRO_INDEX[macro],dx,dz,dist,yaw,pitch,gain,change))

    def vector(self):
        return np.concatenate((self.base(),self.cycle.vector()))

    def base(self):
        v=np.zeros(BASE_HISTORY_DIM,np.float32)
        if not self.recent:return v
        for j,(act,dx,dz,d,y,p,g,c) in enumerate(reversed(self.recent)):
            if j==4:break
            base=j*37
            v[base+act]=1
            v[base+33:base+37]=min(d/2,1),y/180,max(-1,min(1,p/90)),float(g)
        dx,dz,d,turn,net,pitch=0.,0.,0.,0.,0.,0.
        for _,x,z,m,y,p,_,_ in self.recent:
            dx+=x;dz+=z;d+=m;turn+=abs(y);net+=y;pitch+=abs(p)
        v[-12:]=(min(self.failed/8,1),self.last_failed,min(self.last_dist/2,1),
                 min(self.flips/8,1),min(turn/480,1),max(-1,min(net/480,1)),
                 min(pitch/360,1),min(math.hypot(dx,dz)/12,1),min(d/12,1),
                 min(self.dry/8,1),min(math.log1p(self.idle)/math.log(1025),1),
                 self.recent[-1][-1])
        return v

def replay_history(trace):
    """Index t corresponds to trace[t] BEFORE labels[t]. No episode carryover."""
    h=OutcomeHistory()
    for a,b in zip(trace,trace[1:]):
        yield h.vector()
        h.update(b['macro'],a,b)
