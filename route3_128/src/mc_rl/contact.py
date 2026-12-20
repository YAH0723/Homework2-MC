"""Last movement veto. The local training grid supplies collision types only."""
import math
from mc_rl.dry_travel import project,xy
from mc_rl.privileged import BLOCK_CODES
from mc_rl.woodcraft import wrap

SPIKE=BLOCK_CODES['cactus']
STRIDE={'back':2.1,'forward':2.3,'forward_jump':2.9,'sprint_jump':6.3}


def encounter(t,s,d,length):
    if not t or not t.has_spikes:return
    # Sample the swept player width, including shoulder grazes and landing drift.
    n=math.ceil(length/.16)
    x0,z0=xy(s)
    y=math.floor(s['y'])
    for i in range(1,n+1):
        x,z=project(s,d,length*i/n)
        for a in range(math.floor(x-.39),math.floor(x+.39)+1):
            for b in range(math.floor(z-.39),math.floor(z+.39)+1):
                if max(abs(x-a-.5),abs(z-b-.5))>max(abs(x0-a-.5),abs(z0-b-.5))+.01:
                    continue  # departing an existing contact must remain possible
                for h in range(y-1,y+3):
                    if t.block(a,h,b)==SPIKE:return a,h,b


def veto(e,s,move):
    if move not in STRIDE or not e.terrain or not e.terrain.has_spikes:return move
    d=180 if move=='back' else 0
    hit=encounter(e.terrain,s,d,STRIDE[move])
    if not hit:return move
    e.step_note.update(cactus=hit,avoid_macro=move)
    e.guard.exits.pending=None
    e.queue.clear()
    e.open_lane=None
    if e.swimming:
        # Keep swimming to breathe if the hazard is above water and air is critical.
        if s['air']<110:return move
        for a in (60,-60):
            if not encounter(e.terrain,s,a,2.7):
                return e.note('仙人掌避障','避开岸边仙人掌，从侧面上岸',e._turn_towards(s,s['yaw']+a))
        return move
    options=[]
    for a in (0,-15,15,-30,30,-45,45,-60,60,-90,90,-120,120,180):
        if abs(wrap(a-d))<10 or encounter(e.terrain,s,a,3.1):continue
        if e._wet_ahead(s,a) or e.hazard(s,a):continue
        path,bad=e.terrain.straight(s,s['yaw']+a,1.9,{})
        if bad or not path or any(not e.terrain.stand(*q) for q in path):continue
        x,z=project(s,a,2.5)
        away=math.hypot(x-hit[0]-.5,z-hit[2]-.5)
        score=abs(wrap(a-d))/36-away+.25*e.trail_cost(s,a)
        if e.guard.note.get('loss') and a==180:score-=8
        options.append((score,a))
    if not options:
        return e.note('仙人掌避障','没有安全的整步通道，先停下再看侧面','turn_right_big')
    _,a=min(options)
    e.lane=s['yaw']+a
    e.travel=0
    if a==180 and d==0 and e.guard.note.get('loss'):
        return e.note('仙人掌避障','背后为安全干地，立即退离接触面','back')
    turn=e._turn_towards(s,e.lane)
    return e.note('仙人掌避障','整步会擦到仙人掌，转向有净空的通道',turn or 'forward')
