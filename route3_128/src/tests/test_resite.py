"""Regression cases for expired danger and a motionless, invalid shaft site."""
import pytest
from tests.test_field import flat,k,choose

ROT={'turn_left':-15,'turn_right':15,'turn_left_big':-60,'turn_right_big':60}

def act(env):
    op=choose(env)
    env.state['yaw']+=ROT.get(op,0)
    env.mem.ticks+=8
    return op

def test_stale_alarm_must_not_commit_shelter_before_deadline():
    env,g=flat()
    e=env.expert
    g[k(0,-2,0)]=9
    e.guard.mark((5,2),5432)
    env.mem.ticks=8152
    choose(env)
    assert not e.field.committed
    assert not e.step_note['risk'] and e.step_note['shelter_trigger']==11700
    assert not e.guard.recent

def test_danger_boundary_and_independent_low_health():
    env,g=flat()
    e=env.expert
    choose(env)
    e.guard.mark((7,2),100)
    e.guard.mark((-6,0),150)
    env.mem.ticks=1700
    assert e.field.budget(e,env.state,9800)==9000
    env.mem.ticks=1750
    assert e.field.budget(e,env.state,9800)==9800
    env.state['life']=15.
    assert e.field.budget(e,env.state,9800)==9000

@pytest.mark.parametrize('task',['shelter','survive_day','nightfall'])
def test_still_on_rim_move_then_recheck_before_dig(task):
    env,g=flat(task)
    env.mem.ticks=11700 if task in ("survive_day","nightfall") else 10500
    env.state.update(x=.09,z=.34,yaw=0.)
    g[k(0,-1,0)]=1
    # Only the rear is dry. No underground block observations are changed
    # until a simulated move has actually left this edge.
    for x in range(-4,5):
        for z in range(-4,5):
            if z>0 or abs(x)>0:g[k(x,-1,z)]=7
    for _ in range(9):
        op=act(env)
        assert op!='dig_down' and env.expert.shaft_anchor is None
        if op in ('forward','back','forward_jump'):break
    assert op in ('forward','back')
    assert (env.state['yaw']+(180 if op=='back' else 0))%360==180
    env.state['z']-=1.6
    for x in range(-4,5):
        for z in range(-4,5):g[k(x,-1,z)]=4
    assert act(env)=='sneak'
    assert act(env)=='dig_down'

def test_invalid_stopped_ground_can_use_transit_not_just_perfect_shafts():
    env,g=flat('shelter')
    for x in range(-5,6):
        for z in range(-5,6):g[k(x,-1,z)]=9
    g[k(0,-1,0)]=1
    ops=[act(env) for _ in range(12)]
    assert 'dig_down' not in ops and env.expert.shaft_anchor is None
    assert 'forward' in ops
    assert env.state['yaw']!=0

def test_keep_heading_through_turns_but_recheck_new_water():
    env,g=flat('shelter')
    env.state.update(yaw=0.,x=.5,z=.5)
    g[k(0,-2,0)]=9
    for x in range(-4,5):
        for z in range(-4,5):
            if x>=0 and (x or z):g[k(x,-1,z)]=7
    assert act(env).startswith('turn_')
    goal=env.expert.step_note['site_heading']
    for _ in range(5):
        op=act(env)
        assert env.expert.step_note['site_heading']==goal
        if op=='forward':break
    assert op=='forward'
    x,y,z=env.expert.step_note['site_candidate']
    g[k(x,-1,z)]=7
    act(env)
    assert env.expert.step_note.get('site_candidate')!=(x,y,z)
    assert env.expert.shaft_anchor is None

def test_safe_site_requires_stability_and_danger_clears_without_new_alerts():
    env,g=flat('survive_day')
    env.mem.ticks=12000
    env.expert.guard.mark((0,0),100)
    env.mem.last_macro='forward'
    assert act(env)=='sneak'
    assert act(env)=='dig_down'
    assert not env.expert.guard.recent
