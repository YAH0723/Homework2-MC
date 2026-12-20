from tests.test_recovery import ring,step,TURNS
from mc_rl.privileged import grid_index as k

def test_dive_beats_shore_loop_cut_and_turn_then_resumes():
    env=ring()
    e=env.expert
    env.priv['grid'][k(0,0,0)]=7
    env.priv['ray']=dict(type='dirt',distance=.5)
    for air in (299,291,260,120,8):
        e.blocked=3
        e.bank_yaw=90
        env.state.update(air=air)
        assert step(env)=='forward_jump'
        assert e.route_phase=='上浮换气'
    env.state['air']=300
    assert step(env) in TURNS
    assert step(env)=='forward_jump'
    assert e.route_phase=='上岸'
    env.reset('torch',999)
    assert not e.water_event and e.dive_y is None

def test_low_roof_requires_failed_strokes_and_open_side():
    env=ring(4)
    env.state.update(air=220)
    g=env.priv['grid']
    for z in (0,1,2):g[k(0,2,z)]=5
    assert step(env)==step(env)=='forward_jump'
    assert step(env) in TURNS
    assert step(env)=='forward_jump'

def test_avoid_open_sea_with_no_visible_exit():
    env=ring()
    for x in range(3,10):
        for z in range(-9,10):env.priv['grid'][k(x,-1,z)]=7
    for _ in range(9):assert step(env) in set(TURNS)|{'sneak'}

def test_side_drop_and_airborne_brake():
    env=ring(4)
    env.expert.grid=env.priv['grid']
    for z in (1,2,3):
        env.expert.grid[k(1,-1,z)]=7
    assert env.expert._edge(env.state)
    env.mem.last_macro='forward_jump'
    env.expert.grid[k(0,-1,0)]=1
    env.expert.grid[k(0,-1,1)]=7
    assert step(env)=='sneak'
    assert env.expert.route_phase=='避险'
    assert env.expert.brake_edge(env.state) is None
