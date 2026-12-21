import numpy as np
from mc_rl.task_env import TaskEnv,make_base_factory
from mc_rl.expert import Expert
from mc_rl.macros import MACROS, MACRO_INDEX
from mc_rl.privileged import GRID_CELLS,grid_index

def setup_route(name):
    env=TaskEnv(make_base_factory('mock'),expert=Expert(seed=1000),pov_size=128)
    env.reset(name,7777)
    return env

def test_moving_stall_only():
    env=setup_route('eat')
    s=env.state
    s.update(meat=1,beef=1,hand="beef",food=20)
    assert env.expert.act(s,{},env.mem,env.tracker)=='sprint_jump'
    env.mem.last_macro='sprint_jump'
    assert env.expert.act(s,{},env.mem,env.tracker)=='forward_jump'
    env.mem.last_macro='forward_jump'
    assert env.expert.act(s,{},env.mem,env.tracker) in ('back','turn_left_big','turn_right_big')
    env.mem.last_macro='turn_left_big'
    env.expert.act(s,{},env.mem,env.tracker)
    assert env.expert.blocked<=2
    env.reset('craft',7778)
    assert env.expert.tree is None and not env.expert.queue and env.expert.prev is None

def test_table_failure_is_bounded():
    env=setup_route('tools')
    env.tracker.collected['log']=3
    env.tracker.events['table_placed']=1
    s=env.state
    s.update(planks=10,stick=4,table_near=1)
    history=[]
    for i in range(12):
        m=env.expert.act(s,{},env.mem,env.tracker)
        history.append(m)
        env.mem.last_macro=m
    assert 'back' in history and 'craft_table' in history
    assert history[:3]==['craft_sword','craft_sword','back']

def test_shared_day_clock_and_safety():
    def choice(name,tick):
        env=setup_route(name)
        env.mem.ticks=tick
        env.tracker.collected['log']=3
        env.tracker.events['table_placed']=1
        env.state.update(wooden_pickaxe=1,wooden_sword=1,hand='wooden_pickaxe',log=2)
        return env.expert.act(env.state,{},env.mem,env.tracker)
    for tick in (2400,7500,9700,10800,11999):
        assert choice('nightfall',tick)==choice('survive_day',tick)!='dig_down'
    assert choice('nightfall',12000)==choice('survive_day',12000)=='dig_down'

def test_real_grid_and_mask():
    for name in ('wood','explore','craft','tools','hunt','eat','torch','shelter','nightfall','survive_day'):
        env=setup_route(name)
        grid=np.ones(GRID_CELLS,dtype=np.int8)
        grid[grid_index(0,-1,0)]=4
        grid[grid_index(0,1,2)]=2
        env.state['yaw']=0
        env.priv=dict(grid=grid,entities=[],ray=None)
        lab=env.expert_action()
        assert env.observation({})['mask'][lab] and MACROS[lab]!='noop'
        assert env.expert.route_reason

def test_turn_after_blocked_jump_releases_blocked_direction():
    env=setup_route('explore')
    s=env.state
    grid=np.ones(GRID_CELLS,dtype=np.int8)
    for i in range(-5,6):
        for j in range(-5,6):
            grid[grid_index(i,-1,j)]=4
    s['yaw']=0
    s['x']=s['z']=.5
    e=env.expert
    e.blocked=2
    e.mem=env.mem
    p=dict(grid=grid,entities=[],ray=None)
    e.grid=grid
    turn=e.detour(s,'blocked')
    e.prev=dict(s)
    s['yaw']=60 if 'right' in turn else -60
    env.mem.last_macro=turn
    assert e.act(s,p,env.mem,env.tracker) in ('forward','forward_jump')

def test_walled_in_cannot_turn_forever():
    env=setup_route('explore')
    s=env.state
    s['x']=s['z']=.5
    grid=np.full(GRID_CELLS,4,dtype=np.int8)
    for y in (0,1,2):grid[grid_index(0,y,0)]=1
    p=dict(grid=grid,entities=[],ray=None)
    for i in range(8):
        action=env.expert.act(s,p,env.mem,env.tracker)
        env.mem.last_macro=action
        if action in ('chop','forward','forward_jump','back'):break
        s['yaw']+=60 if 'right' in action else -60
    assert i<7

def test_distance_search_does_not_orbit_on_open_terrain():
    env=setup_route('explore')
    e=env.expert
    s=env.state
    s.update(yaw=19.,pitch=0.)
    e.grid=None
    e.mem=env.mem
    for i in range(1,6):
        e.travel=14
        assert e.explore_route(s,{})=='forward'

def test_search_scans_do_not_accumulate_heading_error():
    env=setup_route('hunt')
    e=env.expert
    s=env.state
    s.update(yaw=170.,pitch=0.)
    e.grid=None
    e.mem=env.mem
    for i in range(1,8):
        e.travel=14
        e.explore_route(s,{},'寻找动物',run=True)
        s['yaw']=e.lane
        assert abs(e.lane-170)<=15

def test_surfacing_is_not_proof_of_climbing_ashore():
    # Two ineffective swimming jumps may raise the camera while leaving water underfoot.
    env=setup_route('eat')
    e=env.expert
    s=env.state
    s.update(yaw=0.,pitch=0.,x=.5,z=.5,y=64.,air=300)
    g=np.ones(GRID_CELLS,dtype=np.int8)
    g[grid_index(0,-1,0)]=7
    g[grid_index(0,0,1)]=g[grid_index(0,1,1)]=4
    p=dict(grid=g,entities=[],ray={'type':'dirt','distance':.55})
    e.prev=dict(s)
    e.last_intent=env.mem.last_macro='forward_jump'
    e.blocked=1
    e.water_tries=2
    assert e.act(s,p,env.mem,env.tracker)=='chop'
    assert e.route_phase=='上岸'

def test_water_exit_cannot_immediately_undo_detour():
    env=setup_route('eat')
    s=env.state
    s.update(yaw=0.,pitch=0.,x=.5,z=.5,y=63.,air=300)
    g=np.ones(GRID_CELLS,dtype=np.int8)
    g[grid_index(0,0,0)]=7
    g[grid_index(0,0,1)]=g[grid_index(0,1,1)]=5
    g[grid_index(0,0,2)]=4
    g[grid_index(-2,0,1)]=4
    e=env.expert
    e.mem=env.mem
    e.grid=g
    e.blocked=2
    turn=e.water_route(s,{})
    assert turn=='turn_right_big'
    s['yaw']=60
    e.blocked=0
    env.mem.decisions+=1
    assert e.water_route(s,{})=='forward_jump'
    env.reset('eat',7778)
    assert not e.shore_exclude
