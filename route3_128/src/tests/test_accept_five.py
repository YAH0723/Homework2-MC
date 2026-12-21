"""Local incident geometry and teacher-only actions. No world seed in the policy."""
import pytest
from tests.test_field import flat, choose, k
from tests.test_branches import setup_table
from tests.test_recovery import TURNS
from tests.test_teacher_priorities import step
from mc_rl.privileged import encode_block
from mc_rl.terrain import Terrain
from mc_rl.mining import Drift
from mc_rl.day_safety import rim_departure, safe_motion
from mc_rl.site_choice import footprint


def test_leaf_canopy_with_no_ground_still_has_a_table_location():
    env,g=setup_table()
    for x in range(-3,4):
        for z in range(-3,4):
            g[k(x,-1,z)]=3
    for _ in range(6):
        op=step(env)
        if op=='place_table':break
        if op in TURNS:env.state['yaw']+=TURNS[op]
    assert op=='place_table'
    first=footprint(env.state)
    assert step(env)!='place_table'
    assert first in env.expert.bench.failed


def test_bench_reversals_are_bounded_even_when_both_strides_are_open():
    env,g=setup_table()
    for a in range(-4,5):
        for b in range(-4,5):g[k(a,-1,b)]=3
    e=env.expert
    e.mem=env.mem
    e.grid=g
    # All nearby placements have already failed, including the leaf fallback.
    e.bench.failed={(a,64,b):9999 for a in range(-4,5) for b in range(-4,5)}
    seen=[]
    for i in range(12):
        env.state['z']=.4 if i%2==0 else 2.1
        e.at_start=env.state.copy()
        e.terrain=Terrain(env.state,g)
        e.step_note={}
        seen.append(e.bench.choose(e,env.state))
        if e.step_note.get('table_escape'):break
    assert e.step_note.get('table_escape')
    assert len(seen)<=6


def dry_step():
    env,g=flat('eat')
    env.state.update(x=.81,z=.37,yaw=-90.)
    for x in range(-3,1):
        for dy in (-1,-2,-3):g[k(x,dy,0)]=1
    for x in (2,3,4):g[k(x,0,0)]=4
    e=env.expert
    e.mem=env.mem
    e.grid=g
    e.terrain=Terrain(env.state,g)
    e.step_note={}
    return env,g


def test_supported_rim_can_walk_to_a_single_riser():
    env,g=dry_step()
    e=env.expert
    e.mem=env.mem
    e.grid=g
    assert rim_departure(e,env.state)=='forward'
    assert safe_motion(e,env.state,'forward')=='forward'
    g[k(2,0,0)]=8
    e.terrain=Terrain(env.state,g)
    assert safe_motion(e,env.state,'forward')!='forward'


@pytest.mark.parametrize('offset,bad', [((2,0,0),8),((1,-1,0),0),((2,1,0),7),((1,0,0),12),((2,2,0),8)])
def test_rim_escape_does_not_ignore_hazards(offset,bad):
    env,g=dry_step()
    g[k(*offset)]=bad
    e=env.expert
    e.mem=env.mem
    e.grid=g
    e.terrain=Terrain(env.state,g)
    assert rim_departure(e,env.state)!='forward'


def test_mine_approach_veto_releases_only_the_rejected_entry():
    env,g=flat('nightfall')
    for h in (-1,-2,-3):g[k(0,h,2)]=1
    e=env.expert
    e.mem=env.mem
    e.grid=g
    e.terrain=Terrain(env.state,g)
    e.step_note={}
    original=(.5,65,3.5)
    e.wall=Drift(original,0)
    e.route_phase='锁定石壁'
    op=safe_motion(e,env.state,'forward')
    assert op not in ('forward','forward_jump')
    assert e.wall is None and original in e.bad_entries
    assert not e.retired


def test_mining_progress_is_not_retired_by_a_defensive_veto():
    env,g=flat('nightfall')
    for h in (-1,-2,-3):g[k(0,h,2)]=1
    e=env.expert
    e.mem=env.mem
    e.grid=g
    e.terrain=Terrain(env.state,g)
    e.step_note={}
    e.wall=Drift((.5,65,3.5),0)
    e.route_phase='紧急撤离'
    safe_motion(e,env.state,'forward')
    assert e.wall and not e.bad_entries


def test_turn_away_from_head_height_torch_face():
    env,g=flat('torch')
    env.state.update(torch=4,x=.30,z=.7,yaw=60.,pitch=15.)
    g[k(-1,1,0)]=4
    g[k(-1,0,0)]=4
    assert step(env) in TURNS
    for _ in range(6):
        env.state['yaw']+=TURNS[env.mem.last_macro]
        if step(env)=='place_torch':break
    assert env.mem.last_macro=='place_torch'


def test_returned_torch_needs_replacement_despite_event():
    env,g=flat('torch')
    s=env.state
    s.update(torch=4)
    assert step(env)=='place_torch'
    s.update(torch=3,pitch=60.)
    env.tracker.events['torch_placed']=1
    assert step(env)=='sneak'
    s['torch']=4
    for _ in range(8):
        op=step(env)
        if op in TURNS:s['yaw']+=TURNS[op]
        if op=='place_torch':break
    assert op=='place_torch' and s['yaw']!=0
    s['torch']=3
    for _ in range(10):
        assert step(env)!='place_torch'


@pytest.mark.parametrize('name',['snow_layer','minecraft:snow_layer'])
def test_thin_snow_over_dirt_can_start_a_safe_shaft(name):
    env,g=flat('survive_day')
    env.mem.ticks=12000
    env.state.update(hand='air',dirt=1)
    for x in range(-3,4):
        for z in range(-3,4):g[k(x,0,z)]=encode_block(name)
    assert step(env)=='dig_down'


@pytest.mark.parametrize('block',[1,7,8,0])
def test_thin_snow_does_not_create_solid_support(block):
    env,g=flat('nightfall')
    env.mem.ticks=12000
    g[k(0,0,0)]=encode_block('snow_layer')
    g[k(0,-1,0)]=block
    assert step(env)!='dig_down'
    assert encode_block('snow')!=1 and encode_block('unmapped_block')==0
