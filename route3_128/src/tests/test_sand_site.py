"""Teacher-only synthetic grids. Do not count as game successes."""
import pytest
from tests.test_field import flat,k,choose
from mc_rl.macros import expand
from mc_rl.privileged import encode_block

def sandy(task='shelter',floor='sand',roof='dirt'):
    env,g=flat(task)
    env.mem.ticks=12000
    env.state.update(dirt=int(roof=='dirt'),cobblestone=int(roof=='cobblestone'),torch=4,hand='air')
    for i in range(-4,5):
        for j in range(-4,5):
            for h in range(-3,0):g[k(i,h,j)]=encode_block(floor)
    return env,g

@pytest.mark.parametrize('task',['shelter','nightfall','survive_day'])
@pytest.mark.parametrize('material',['sand','gravel'])
@pytest.mark.parametrize('roof',['dirt','cobblestone'])
def test_supported_floor_and_real_roof_material(task,material,roof):
    env,g=sandy(task,material,roof)
    env.state['wooden_pickaxe']=0
    assert choose(env)=='dig_down'
    env.state['y']-=3
    for i,j in ((1,0),(-1,0),(0,1),(0,-1)):
        for h in range(3):g[k(i,h,j)]=9
    env.mem.ticks+=48
    assert choose(env)=='seal_above'
    assert expand('seal_above',env.state,8)[-1]['place']==roof

@pytest.mark.parametrize('i,h,j,material',[(1,-3,0,1),(1,-2,0,7),(0,-3,0,8),
    (0,-2,0,1),(0,-3,0,0),(0,1,1,12),(0,0,1,7),(1,-1,0,0)])
def test_reject_unsafe_sand(i,h,j,material):
    env,g=sandy()
    g[k(i,h,j)]=material
    assert choose(env)!='dig_down'
    assert env.expert.shaft_anchor is None

def test_no_blocks_no_sand_shaft():
    env,g=sandy(roof=None)
    assert choose(env)!='dig_down'
    assert env.expert.shaft_anchor is None

def test_walk_across_invalid_sites_then_brake_only_at_safe_candidate():
    env,g=sandy()
    # Broad bad substrate so there is no adjacent viable site to turn to.
    for x in range(-4,5):
        for z in range(-4,5):g[k(x,-3,z)]=1
    for i in range(4):
        env.mem.last_macro='forward'
        env.state['z']+=1.6
        assert choose(env)=='forward'
        assert env.expert.shaft_anchor is None
        env.mem.ticks+=8
    for x in range(-4,5):
        for z in range(-4,5):g[k(x,-3,z)]=9
    env.state['z']+=1.6
    assert choose(env)=='sneak'
    assert env.expert.shaft_anchor is None
    assert choose(env)=='dig_down'

def test_recheck_after_braking_and_avoid_digging_on_momentum():
    env,g=sandy()
    env.mem.last_macro='forward'
    assert choose(env)=='sneak'
    g[k(0,-2,0)]=8
    env.state['z']+=.18
    assert choose(env) not in ('sneak','dig_down')
    assert env.expert.shaft_anchor is None

def test_small_gap_turns_to_site_with_clear_side_support():
    env,g=sandy()
    g[k(0,-3,0)]=1
    env.state['z']=2.1
    env.mem.last_macro='forward'
    assert choose(env).startswith('turn_')
    x,y,z=env.expert.step_note['site_candidate']
    assert abs(x)+abs(z-2)>1
    assert not env.expert.step_note['site_transit']

def test_nearby_firm_site_preferred_over_loose():
    env,g=flat('shelter')
    env.state.update(dirt=2)
    g[k(0,-3,0)]=1
    g[k(0,-1,2)]=9
    choose(env)
    x,y,z=env.expert.step_note['site_candidate']
    assert abs(x)+abs(z-2)>1
    assert not env.expert.step_note['site_transit']
