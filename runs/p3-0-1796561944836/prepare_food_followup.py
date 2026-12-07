from pathlib import Path
root=Path(__file__).resolve().parent
path=root/"p30_real.py"
src=path.read_text()
src=src.replace("from mc_rl.privileged import GRID_CELLS, grid_index","from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, GRID_MIN, GRID_MAX, grid_index")
src=src.replace('prefix=(), table_drill=False, deadline=None):','prefix=(), table_drill=False, deadline=None, assist_hunger=False):')
src=src.replace('    label_ids = []','    label_ids = []\n    food_wait = 0')
src=src.replace('                if decision <= len(prefix):','''                food_wait = food_wait + 1 if task == "eat" and prior["meat"]>=1 and prior["food"]>=20 else 0
                if decision <= len(prefix):''',1)
before='''                elif policy is None:
                    selected = env.expert.act'''
after='''                elif assist_hunger and food_wait >= 16 and prior["air"]>=299:
                    selected = open_sprint(env.expert, prior, env.priv)
                    events, internal = [["scripted_hunger_route"]], {}
                elif policy is None:
                    selected = env.expert.act'''
assert src.count(before)==1
src=src.replace(before,after)
src=src.replace('"intentional_table_pickup", "intentional_table_pickup_without_entity"):', 
                '"intentional_table_pickup", "intentional_table_pickup_without_entity", "scripted_hunger_route"):')
src=src.replace('def execute_round(mode, jobs, prefix=(), table_drill_seed=None):','def execute_round(mode, jobs, prefix=(), table_drill_seed=None, assist_hunger=False):')
src=src.replace('table_drill=seed == table_drill_seed, deadline=started+950))','table_drill=seed == table_drill_seed, deadline=started+950,\n                                         assist_hunger=assist_hunger))')
anchor='def trace_attempt('
helper='''
def open_sprint(expert, state, priv):
    """Diagnostic movement on the native map before hunger; these actions never become BC labels."""
    grid=(priv or {}).get("grid")
    if grid is None or len(grid)!=GRID_CELLS:
        return expert.sprint_jump(state,priv)
    air=BLOCK_CODES["air"]
    solid={BLOCK_CODES[name] for name in ("dirt","stone","sand","log")}
    x,z=state["x"],state["z"]
    if abs(state["pitch"])>20:
        return "look_level"
    yaw=state["yaw"]
    choices=[]
    for delta in (0,-30,30,-60,60,-90,90,-120,120,-150,150,180):
        a=math.radians(yaw+delta)
        length=0
        for radius in (1,2,3,4,5,6,7):
            dx=math.floor(x-math.sin(a)*radius)-math.floor(x)
            dz=math.floor(z+math.cos(a)*radius)-math.floor(z)
            if not (GRID_MIN[0]<=dx<=GRID_MAX[0] and GRID_MIN[2]<=dz<=GRID_MAX[2]):
                break
            found=any(grid[grid_index(dx,dy-1,dz)] in solid and grid[grid_index(dx,dy,dz)]==air
                      and grid[grid_index(dx,dy+1,dz)]==air for dy in (0,1,-1))
            if not found:
                break
            length+=1
        favor=length-.006*abs(delta)
        if delta==0 and state["stuck"]>=2:
            favor-=4
        choices.append((favor,delta,length))
    _,delta,length=max(choices)
    if length==0:
        return expert._go(state,priv)
    return expert._turn_towards(state,yaw+delta) or "sprint_jump"


'''
assert src.count(anchor)==1
src=src.replace(anchor,helper+anchor)
src=src.replace('("eat",1805,370,True),("wood",1804,95,True),("hunt",1806,125,True),\n                                  ("shelter",1803,92,True)])',
                '("eat",1203,435,True),("eat",1805,310,True),("hunt",1806,115,True),\n                                  ("shelter",1803,88,True)], assist_hunger=True)')
path.write_text(src)

