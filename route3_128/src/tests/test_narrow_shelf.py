"""An overhanging player can step back against a wall, but not into a gap."""
import pytest

from mc_rl.day_safety import _dry_exit, _wall_stop, rim_departure, safe_motion
from mc_rl.terrain import Terrain
from tests.test_field import flat, k, choose
from tests.test_recovery import TURNS


def shelf(dx, wall, yaw):
    env,g=flat()
    g.fill(1)
    g[k(dx,-1,0)]=4 if dx==1 else 3
    g[k(2*dx,0,0)]=wall
    env.state.update(x=.7792 if dx==1 else .2059,z=.699999988,yaw=yaw)
    env.mem.ticks=12000
    choose(env)
    env.expert.rim_heading=None
    env.expert.last_veto=None
    env.expert.step_note.clear()
    env.expert.terrain=Terrain(env.state,g)
    return env,g


@pytest.mark.parametrize('dx,wall,yaw',[(1,5,-150.),(-1,3,150.)])
def test_recover_onto_only_support(dx,wall,yaw):
    env,g=shelf(dx,wall,yaw)
    e,s=env.expert,env.state
    assert not any(_dry_exit(e.terrain,s,d) for d in range(-165,181,15))
    turn=safe_motion(e,s,'forward')
    assert TURNS[turn]==60*dx and e.rim_heading
    s['yaw']+=TURNS[turn]
    env.mem.ticks+=8
    env.mem.last_macro=turn
    assert choose(env)=='forward'
    assert e.step_note['rim_exit'] and not e.rim_heading
    x,z=e.step_note['wall_stop']
    assert dx<x<dx+1 and .3<=z<=.7


@pytest.mark.parametrize('wall',[0,1,7,8,11,12])
def test_hazard_unknown_memory_and_missing_wall_not_stops(wall):
    env,g=shelf(1,wall,-90.)
    assert not _wall_stop(env.expert.terrain,env.state,0)
    assert safe_motion(env.expert,env.state,'forward') in TURNS


def test_cancel_when_support_disappears_or_player_would_slide():
    env,g=shelf(1,5,-150.)
    e,s=env.expert,env.state
    assert not _wall_stop(e.terrain,s,75)
    assert safe_motion(e,s,'forward')=='turn_right_big'
    s['yaw']=-90.
    env.mem.ticks+=8
    g[k(1,-1,0)]=1
    e.terrain=Terrain(s,g)
    assert not rim_departure(e,s) and not e.rim_heading


def test_repeated_veto_on_level_ground_commits_to_dry_lane():
    env,g=flat()
    for h in (-1,-2,-3):g[k(0,h,2)]=1
    choose(env)
    e,s=env.expert,env.state
    e.last_veto=None
    assert safe_motion(e,s,'forward') in TURNS and not e.rim_heading
    env.mem.ticks+=16
    move=safe_motion(e,s,'forward')
    for _ in range(8):
        assert move in TURNS and e.rim_heading
        s['yaw']+=TURNS[move]
        env.mem.ticks+=8
        move=choose(env)
        if move=='forward':break
    assert move=='forward' and _dry_exit(e.terrain,s,0)


def test_overlapping_two_canopy_blocks_and_one_wall():
    env,g=shelf(-1,3,-225.)
    e,s=env.expert,env.state
    s.update(x=.254477,z=.764001)
    g[k(-1,-1,1)]=g[k(-2,-1,1)]=3
    g[k(-3,0,1)]=3  # the next canopy also blocks the diagonal route
    e.terrain=Terrain(s,g)
    assert len(e.terrain.rim)==2
    move=safe_motion(e,s,'forward')
    for _ in range(5):
        assert move in TURNS and e.rim_heading
        s['yaw']+=TURNS[move]
        env.mem.ticks+=8
        move=choose(env)
        if move=='forward':break
    assert move=='forward'
    assert e.step_note['wall_stop']==pytest.approx((-.7,.764001))
    # Neither a side-only collision nor a dangerous neighbour is a stop.
    g[k(-2,0,0)],g[k(-2,0,1)]=1,3
    assert not _wall_stop(Terrain(s,g),s,0)
    g[k(-2,0,0)]=3
    for hazard in (0,7,8,12):
        g[k(-1,0,1)]=hazard
        assert not _wall_stop(Terrain(s,g),s,0)


def test_longer_shelf_requires_continuous_floor():
    env,g=shelf(1,1,-90.)
    s=env.state
    g[k(2,-1,0)]=g[k(3,1,0)]=5
    assert _wall_stop(Terrain(s,g),s,0)==pytest.approx((2.7,s['z']))
    g[k(2,-1,0)]=1
    assert not _wall_stop(Terrain(s,g),s,0)
