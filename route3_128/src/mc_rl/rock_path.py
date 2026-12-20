"""Local rock approach. Terrain is used only for transit, never to discover ore."""
import math
from mc_rl.terrain import SOLID
from mc_rl.macros import expand
from mc_rl.woodcraft import face_cell, target_angles, wrap

MATERIALS={2:('log','log2'),3:('leaves','leaves2'),4:('dirt','grass'),
           5:('stone',),9:('sand','gravel')}
NEAR=((0,1,0),(1,0,0),(-1,0,0),(0,0,1),(0,0,-1))

def safe_cut(e,s,q):
    x,y,z=q
    t=e.terrain
    v=t.block(*q)
    if v not in MATERIALS or (v==5 and not s['wooden_pickaxe']):return False
    if e.cut_bad.get(q,0)>e.mem.ticks or e.cut_tries[q]>=3:return False
    if t.block(x,y+1,z)==9:return False
    return all(t.block(x+i,y+j,z+k) not in (0,7,8,12) for i,j,k in NEAR)


def opening(e,s,origin,a,b):
    """Predict passability after clearing the space above a step. Never dig support."""
    t=e.terrain
    x,y,z=origin
    floor=t.block(a,y-1,b)
    body=t.block(a,y,b)
    if floor in (0,7,8,12) or body not in SOLID|{1}:return
    rise=int(body in SOLID)
    if not rise and floor not in SOLID:return
    cells=[(a,y+1,b)]
    if rise:cells.extend(((x,y+2,z),(a,y+2,b)))
    cuts=tuple(c for c in cells if t.block(*c)!=1)
    if not cuts or any(not safe_cut(e,s,c) for c in cuts):return
    # Work and movement are measured in decision intervals (8 ticks).
    work=0
    hand=s['hand']
    for c in cuts:
        v=t.block(*c)
        pick=v==5
        if pick!=(hand=='wooden_pickaxe'):
            work+=len(expand('equip_pickaxe',dict(s,hand=hand),8))
            hand='wooden_pickaxe' if pick else 'air'
        work+=len(expand('chop',dict(s,hand=hand),8))
        if not pick:hand='air'
        # A bare hand may need a second strike on a log. Charge vertical aim.
        if v==2:work+=6
        work+=int(c[1]>y+1)*3
        if origin==t.start:
            yaw,pitch,h=target_angles(c[0]+.5-s['x'],c[1]+.5-s['y'],c[2]+.5-s['z'])
            work+=round(abs(wrap(yaw-s['yaw']))/60)+round(abs(pitch-s['pitch'])/15)
    return (a,y+rise,b),cuts,work


def clear_path(e,s,cell):
    t=e.terrain
    if (not safe_cut(e,s,cell) or not t.stand(*t.start) or e.swimming or e.landing
            or abs(s['y']-t.start[1])>.12 or cell[1]<=t.start[1]):return
    yaw,pitch,h=target_angles(cell[0]+.5-s['x'],cell[1]+.5-s['y'],cell[2]+.5-s['z'])
    if h>2.55:return
    e.step_note['rock_cut']=cell
    ray=e.aim_log or {}
    v=t.block(*cell)
    if (ray.get('hit')=='block' and ray.get('type') in MATERIALS[v]
            and 0<ray.get('distance',99)<3 and face_cell(s,ray)==cell):
        equip=(v==5)!=(s['hand']=='wooden_pickaxe')
        if not equip:e.cut_tries[cell]+=1
        return e.note('石壁开路','复核准星后清除挡路的'+ray['type']+'，保留脚下支撑','chop')
    turn=e._turn_towards(s,yaw)
    look=e._pitch_towards(s,max(-75,min(75,pitch)),8)
    if turn or look:return e.note('开路对准','朝向挡路方块，复核高度和材质',turn or look)
    e.cut_bad[cell]=e.mem.ticks+96
    e.step_note['rock_miss']=cell


def approach(e,s,site,recovery):
    planner=e.guard.exits
    goal=tuple(map(math.floor,site))
    e.step_note['rock_goal']=site
    # Recompute using the new geometry after every swing or change of footing.
    if planner.mode!='rock' or planner.way_goal!=goal or planner.rock_start!=e.terrain.start or e.mem.ticks>=planner.until:
        planner.clear()
    planner.way_goal=goal
    if not planner.path:
        planner.plan(e,s,'rock',None,goal)
        planner.rock_start=e.terrain.start
    if not planner.path:return
    e.step_note.update(rock_path=planner.path[:],rock_cost=planner.rock_cost,rock_recovery=recovery)
    # The second cell can block a full stride even when the first is empty.
    prev=e.terrain.start
    for i,nxt in enumerate(planner.path[:2]):
        a,y,b=nxt
        dest,issue=e.terrain._step(prev,a,b)
        if issue or dest!=nxt:
            choice=opening(e,s,prev,a,b) if issue=='wall' else None
            if not choice or choice[0]!=nxt:
                planner.clear()
                return
            target=choice[1][0]
            move=clear_path(e,s,target)
            if move:
                if move=='chop':planner.clear()
                return move
            if i==0:
                planner.clear()
                return
            break
        prev=nxt
    if abs(s['pitch'])>20:return e.note('返回石壁','开路后回正，复查通道','look_level')
    return planner.step(e,s,'rock')
