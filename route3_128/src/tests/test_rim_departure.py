"""Recorded stance, reconstructed grid. No map id in the policy."""
import pytest
from tests.test_field import flat,k,choose
from mc_rl.terrain import Terrain
from mc_rl.day_safety import safe_motion
from mc_rl.dry_travel import project
from tests.test_recovery import TURNS


def corner(yaw=-90.):
    env,g=flat()
    s=env.state
    s.update(x=86.7029385119813,y=68.,z=67.23077479050197,yaw=yaw)
    for x in range(-5,6):
        for z in range(-5,6):
            if x<1 or z>-1:
                for h in (-1,-2,-3):g[k(x,h,z)]=1
    env.mem.ticks=9600
    choose(env)
    e=env.expert
    e.rim_heading=None
    e.step_note.clear()
    e.terrain=Terrain(s,g)
    return env,g


@pytest.mark.parametrize('yaw,macro',[(-90.,'forward'),(-150.,'forward'),(-120.,'forward'),(-30.,'forward'),(-210.,'forward'),(-45.,'forward'),(-180.,'forward'),(-120.,'forward_jump'),(-45.,'sprint_jump'),(0.,'back')])
def test_diagonal_rim_escape(yaw,macro):
    env,g=corner(yaw)
    e=env.expert
    s=env.state
    move=safe_motion(e,s,macro)
    for _ in range(8):
        if move=='forward':break
        assert move in TURNS and e.rim_heading
        s['yaw']+=TURNS[move]
        env.mem.last_macro=move
        env.mem.ticks+=8
        move=choose(env)
    assert move=='forward' and e.step_note['rim_exit']
    assert e.rim_heading is None
    for d in (.8,1.3,1.7,2.25):
        x,z=project(s,0,d)
        assert x>=87 and z<67


@pytest.mark.parametrize('below',[1,7,8,12,0])
def test_cannot_bypass_gap_or_liquid(below):
    env,g=corner()
    e=env.expert
    # Only one supporting corner remains, the entire landing area is unsafe.
    for x in range(1,6):
        for z in range(-5,0):
            if (x,z)!=(1,-1):g[k(x,-1,z)]=below
    assert safe_motion(e,env.state,'forward') not in ('forward','back','forward_jump','sprint_jump')
    assert not e.rim_heading and not e.step_note.get('rim_exit')


def test_heading_revalidated_after_turn():
    env,g=corner()
    e=env.expert
    op=safe_motion(e,env.state,'forward')
    assert op in TURNS and e.rim_heading
    env.state['yaw']+=TURNS[op]
    env.mem.ticks+=8
    g[k(1,0,-1)]=8
    from mc_rl.day_safety import rim_departure
    e.terrain=Terrain(env.state,g)
    assert not rim_departure(e,env.state)
    assert not e.rim_heading


def test_no_support_no_override():
    env,g=corner()
    g[k(1,-1,-1)]=1
    e=env.expert
    e.terrain=Terrain(env.state,g)
    assert not e.terrain.rim
    assert safe_motion(e,env.state,'forward_jump').startswith('turn_')
    assert not e.rim_heading
