import pytest
from mc_rl.mining import Drift
from tests.test_field import flat,choose,k


def gallery():
    env,g=flat()
    env.state.update(hand='wooden_pickaxe',view_brightness=(75.,100.))
    env.expert.wall=Drift((.5,64,1.5),0,'drive',(.5,64,.5),-1)
    for x in (-2,2):g[k(x,1,0)]=5
    return env,g


@pytest.mark.parametrize("pit",[False,True])
def test_both_sides_preserve_floor_and_nearby_portals(pit):
    env,g=gallery()
    if pit:g[k(0,-1,1)]=1
    e=env.expert
    assert choose(env).startswith('turn_left')
    assert e.wall.stage=='area'
    for x in (2,-2):
        env.state['yaw']=-45*x
        env.priv['ray']=dict(type='stone',hit='block',distance=1.5)
        assert choose(env)=='chop' and e.route_phase=='区域侧挖'
        assert e.step_note['area_target']==(x,65,0)
        g[k(x,1,0)]=1
        env.priv['ray']=None
        assert choose(env)!='forward'
        assert e.approach.note.get('block_removed')
    assert not e.retired and (.5,64,1.5) in e.bad_entries


def test_shaft_liquid_darkness_and_priority():
    env,g=gallery()
    g[k(2,2,0)]=8
    assert choose(env).startswith('turn_right')
    env.state['view_brightness']=(6.,10.)
    assert choose(env)!='chop' and env.expert.wall is None
    env,g=gallery()
    choose(env)
    env.state['coal']=1
    assert choose(env)!='chop' and env.expert.wall is None


def test_work_charged_only_after_bounded_failed_strikes():
    env,g=gallery()
    e=env.expert
    e.wall=None
    choose(env)
    o=e.field.outcrops
    o.sites[(.5,64,3.5)]=(0,8)
    o.resume(e,env.state)
    assert o.target
    for t,op in ((16,'equip_pickaxe'),(64,'chop'),(112,'chop'),(160,'chop')):
        env.mem.last_macro=op
        env.mem.ticks=t
        o.work_clock(e,env.state,env.state,dict(type='stone'),False)
        o.resume(e,env.state)
        assert bool(e.step_note.get('rock_escape'))==(t==160)
    o.work_clock(e,env.state,env.state,dict(type='stone'),True)
    assert o.since==160 and o.stalls==0 and o.recovery_until<0


def test_diagonal_reach_counts_removal():
    env,g=gallery()
    env.expert.wall=None
    choose(env)
    env.expert.aim_log=dict(type='stone',hit='block',distance=4.19)
    env.mem.last_macro='chop'
    choose(env)
    assert env.expert.approach.note.get('block_removed')


def test_recheck_while_backing_out():
    env,g=gallery()
    e=env.expert
    e.wall.entry_offset=-5
    g[k(-2,1,0)]=g[k(2,1,0)]=1
    assert choose(env)=='back'
    env.state['z']-=2
    g[k(-1,1,0)]=5
    assert choose(env).startswith('turn_right')
    assert e.wall.stage=='area'
