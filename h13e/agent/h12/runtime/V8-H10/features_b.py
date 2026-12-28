"""Additional BC inputs computed from prior actions and public RGB only."""
import numpy as np
from tracking import relative
from landmarks import landscape
PICK=('forward','forward_jump','sneak','back','look_level','look_down','turn_left','turn_right','chop')
def surface(img):
    sand,land=landscape(img)
    return [sand/3000,land]
def pickup(s,w,kind,hit,blocked):
    a,d=relative(s,w.point)
    u,v=(hit[1:3] if hit else (63.5,63.5))
    du=abs(u-63.5);dv=abs(v-63.5)
    return [a/90,abs(a)/90,d/3,s['pitch']/45,w.pick_steps/4,min(w.chain,3)/2,
            int(blocked>0),int(kind=='trunk'),min(2,du/10),min(2,dv/10),
            min(1,(s['ticks']-w.cut_start)/312),int(w.root_cut)]
