from tests.test_recovery import ring, step, TURNS
from mc_rl.privileged import grid_index as k

def narrow():
    env=ring()
    g=env.priv['grid']
    for x in range(3,10):
        for z in range(-9,10):g[k(x,-1,z)]=7
    for z in (1,2):
        for h in (-1,0,1,2):g[k(0,h,z)]=9
    env.expert.chip=3
    return env

def test_new_obstacle_gets_own_attempt_and_keeps_floor():
    env=narrow()
    e=env.expert
    g=env.priv['grid']
    assert step(env)=='chop'
    assert e.ledge_tries[(0,65,1)]==1
    g[k(0,1,1)]=1
    assert step(env)=='look_up'
    env.state['pitch']=-15
    assert step(env)=='look_up'
    env.state['pitch']=-30
    assert step(env)=='look_up'
    env.state['pitch']=-45
    assert step(env)=='chop'
    assert e.ledge_tries[(0,66,1)]==1
    g[k(0,2,1)]=1
    assert step(env)=='look_level'
    env.state['pitch']=0
    assert step(env)=='forward_jump'
    assert e.ledge_event=='台阶净空已复核'
    assert g[k(0,0,1)]==9
    env.reset('torch',871)
    assert not e.ledge_tries and not e.ledge_target

def test_capped_attempts_do_not_lock_a_different_wall():
    env=narrow()
    for _ in range(3):assert step(env)=='chop'
    assert step(env)=='sneak'
    g=env.priv['grid']
    for x in (1,2):
        for h in (-1,0,1,2):g[k(x,h,0)]=9
    for _ in range(6):
        op=step(env)
        if op=='chop':break
        assert op in TURNS
    assert op=='chop'
    assert env.expert.ledge_tries[(1,65,0)]==1

def test_no_opening_through_lava_or_into_sea():
    for v in (7,8):
        env=narrow()
        env.priv['grid'][k(0,0,2)]=v
        assert step(env)=='sneak'

def test_brush_low_dirt_at_takeoff_not_floor_or_unsupported_sand():
    env=ring(4)
    g=env.priv['grid']
    e=env.expert
    e.grid=g
    e.landing=(.5,-1.)
    e.blocked=1
    g[k(0,0,1)]=4
    g[k(0,2,0)]=4
    for hazard in (7,8,9):
        g[k(0,3,0)]=hazard
        assert e.clear_low_roof(env.state) is None
    g[k(0,3,0)]=1
    for i in range(5):
        assert e.clear_low_roof(env.state)=='look_up'
        env.state['pitch']-=15
    assert e.clear_low_roof(env.state)=='chop'
    g[k(0,2,0)]=1
    assert e.clear_low_roof(env.state)=='look_level'
    assert e.low_roof is None and e.blocked==0
    assert g[k(0,0,1)]==4

def test_late_water_at_end_of_dry_route_forces_recheck():
    env=ring(4)
    e=env.expert
    e.grid=env.priv['grid']
    for x in range(-3,4):
        for z in range(1,7):
            e.grid[k(x,-1,z)]=7
    e.recovery_anchor=(.5,-1.)
    e.recovery_level=1
    e.cross_yaw=0
    e.cross_water=False
    env.mem.last_macro='forward'
    assert step(env) in TURNS
    assert 0 in e.failed_bearings
