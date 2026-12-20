"""Real decision path with synthetic wet, hunting and shelter observations."""
from tests.test_field import flat,k,choose,animal
import pytest

def cliff(g,z=3,v=5):
    for x in (-1,0,1):
        for y in (0,1):
            g[k(x,y,z)]=v

def test_swim_land_return_verify_and_mine():
    env,g=flat()
    e=env.expert
    cliff(g)
    g[k(0,0,0)]=7
    choose(env)
    assert e.swimming and e.step_note['rock_saved'][0][2]=='水域'
    assert not e.wall and not e.step_note.get('rock_return')
    g[k(0,0,0)]=1
    cliff(g,v=1)
    env.mem.ticks=80
    choose(env)
    assert e.landing and not e.step_note.get('rock_return')
    env.state.update(z=-6.5,yaw=180.)
    env.mem.ticks=144
    assert choose(env).startswith('turn')
    assert e.step_note['rock_return']==(.5,64,3.5) and not e.landing
    env.state.update(yaw=0.)
    env.mem.ticks+=8
    assert choose(env)=='forward' and e.route_phase=='返回石壁'
    env.state['z']=1.5
    cliff(g,z=2)
    env.priv['ray']=dict(type='stone',hit='block',distance=1.5)
    env.mem.ticks=220
    assert choose(env)=='equip_pickaxe' and e.step_note['rock_found']==(.5,64,3.5)
    env.state['hand']='wooden_pickaxe'
    env.mem.ticks+=16
    assert choose(env)=='chop' and e.wall and e.route_phase=='试挖石壁'

def test_remember_during_hunt_then_do_not_chain_a_second_hunt():
    env,g=flat()
    env.priv.update(entities=[animal()],ray=dict(hit='entity',type='Chicken',id=5,distance=1.6))
    assert choose(env)=='attack'
    cliff(g)
    env.mem.ticks+=16
    choose(env)
    assert env.expert.step_note['rock_saved'][0][2]=='追猎'
    assert not env.expert.wall and env.expert.prey
    cliff(g,v=1)
    env.state.update(meat=1,chicken=1,z=-9.)
    env.priv.update(entities=[animal(7)],ray=None)
    env.mem.ticks+=16
    assert choose(env)=='forward'
    assert not env.expert.prey and env.expert.route_phase=='返回石壁'

def test_only_exposed_vertical_patches():
    env,g=flat()
    cliff(g,z=5)
    for x in range(-4,5):
        for y in range(4):g[k(x,y,2)]=4
    choose(env)
    assert not env.expert.field.outcrops.sites
    env,g=flat()
    for x in range(-4,5):g[k(x,0,3)]=5
    choose(env)
    assert not env.expert.field.outcrops.sites

def test_return_never_mines_memory_through_water():
    env,g=flat()
    cliff(g)
    for x in range(-5,6):g[k(x,-1,2)]=7
    for n in range(2):
        assert choose(env) not in ('forward','forward_jump','chop')
        assert not env.expert.wall
        env.mem.ticks+=8
    assert env.expert.field.outcrops.sites
    cliff(g,v=1)
    env.mem.ticks=180
    choose(env)
    assert not env.expert.field.outcrops.sites and env.expert.step_note['rock_release']

@pytest.mark.parametrize('why',['coal','torch','reset','expiry','danger','deadline'])
def test_rock_memory_preemption(why):
    env,g=flat()
    cliff(g,z=7)
    choose(env)
    assert env.expert.field.outcrops.sites
    cliff(g,z=7,v=1)
    env.mem.ticks=100
    if why=='danger':env.expert.guard.mark((0.,7.),90)
    if why=='deadline':env.mem.ticks=12000
    if why=='expiry':env.mem.ticks=4210
    if why=='reset':env.reset('survive_day',111021)
    if why in ('coal','torch'):env.state[why]=1
    if why!='reset':
        choose(env)
        assert not env.expert.step_note.get('rock_return')
    if why=='deadline':assert env.expert.field.committed
    elif why=='danger':assert env.expert.field.outcrops.sites
    else:assert not env.expert.field.outcrops.sites

def test_stale_search_rim_old_case():
    env,g=flat()
    e=env.expert
    e.field.started=1200
    e.field.last_progress=4100
    env.mem.ticks=7504
    g[k(0,-2,0)]=1
    choose(env)
    assert e.step_note['stale_search'] and e.step_note['shelter_trigger']==11700
    assert not e.field.committed
    g[k(0,-2,0)]=4
    env.mem.ticks=10000
    choose(env)
    assert not e.field.committed and e.step_note['shelter_trigger']==12000
    env.mem.ticks=12000
    choose(env)
    assert e.field.committed

def test_life_overrides_new_deadline():
    env,g=flat()
    env.state['life']=9
    env.mem.ticks=7800
    choose(env)
    assert env.expert.field.committed
