"""Real incident patterns on synthetic grids, with negative controls."""
import pytest
from tests.test_port20 import scene,k,choose
from mc_rl.privileged import encode_block, ENTITY_CODES, CODE_NAMES
from mc_rl.contact import encounter
from mc_rl.fieldwork import shaft_site
from mc_rl.terrain import Terrain
from mc_rl.teachers import TEACHERS

def flat(task='survive_day'):
    env,g=scene(task)
    env.state.update(wooden_sword=1,wooden_pickaxe=1,hand='wooden_sword',meat=0,chicken=0)
    for x in range(-10,11):
        for z in range(-10,11):
            for h in (-2,-3):g[k(x,h,z)]=4
    return env,g

@pytest.mark.parametrize('task',list(TEACHERS))
def test_guard_all_tasks(task):
    from mc_rl.contact import veto
    env,g=flat(task)
    g[k(-1,0,2)]=g[k(-1,1,2)]=encode_block('cactus')
    assert CODE_NAMES[encode_block('minecraft:cactus')]=='cactus'
    env.state.update(x=.25,z=.26)
    choose(env)
    e=env.expert
    for op in ('forward','forward_jump','sprint_jump'):
        assert veto(e,env.state,op) not in ('forward','forward_jump','sprint_jump')
    assert veto(e,env.state,'back')=='back'

def test_side_and_long_stride():
    env,g=flat('explore')
    env.state.update(x=.25,z=.26)
    g[k(-1,0,2)]=12
    assert choose(env).startswith('turn_')
    assert env.expert.step_note['cactus']==(-1,64,2)
    g[k(-1,0,2)]=1
    g[k(0,0,5)]=12
    t=Terrain(env.state,g)
    assert encounter(t,env.state,0,6.3) and not encounter(t,env.state,0,2.3)

def animal(id=5,name='Chicken',z=2.):
    return dict(name=name,id=id,dx=0.,dy=0.,dz=z)

@pytest.mark.parametrize('task',['survive_day','hunt'])
def test_retire_after_meat_only_matching_animal(task):
    env,g=flat(task)
    env.priv.update(entities=[animal()],ray=dict(hit='entity',type='Chicken',id=5,distance=1.6))
    assert choose(env)=='attack'
    env.mem.ticks+=16
    env.state.update(meat=1,chicken=1)
    env.priv['ray']=None
    choose(env)
    e=env.expert
    assert e.prey_id is None and e.step_note['meat_credit']==[('Chicken',5)]
    env.priv['entities'].append(animal(7,z=3.))
    choose(env)
    assert e.prey_id==7
    env.reset(task,95432)
    assert not e._hunt_skip

def test_same_species_other_drop_and_switched_target():
    env,g=flat()
    e=env.expert
    e._start_hunt(('Pig',(.5,64,2.),4),1)
    e._start_hunt(('porkchop',(.5,64,2.),9),3)
    e.step_note={}
    e.meat_collected(dict(porkchop=1),{},env.mem)
    assert {i[2] for i in e._hunt_skip}=={4,9}
    e._start_hunt(('Chicken',(.5,64,2.),6),4)
    e.meat_collected(dict(beef=1),{},env.mem)
    assert not any(i[2]==6 for i in e._hunt_skip)

@pytest.mark.parametrize('x,h,z,material',[(0,-2,0,1),(0,-3,0,9),(1,-1,0,7),(0,-2,1,8),(0,0,1,12),(0,-2,1,1)])
def test_unsafe_site_skipped(x,h,z,material):
    env,g=flat('shelter')
    g[k(x,h,z)]=material
    assert choose(env)!='dig_down'
    assert env.expert.shaft_anchor is None and env.expert.step_note.get('site_reject')

def test_no_shaft_in_thin_floor():
    env,g=scene('shelter')
    assert choose(env)!='dig_down'
    assert env.expert.shaft_anchor is None

def test_stale_search_does_not_preempt_scouting_or_fresh_ore():
    env,g=flat()
    e=env.expert
    e.field.started=2000
    e.field.last_progress=3400
    env.mem.ticks=8400
    assert choose(env)!='dig_down'
    assert e.step_note['stale_search'] and not e.field.committed
    env.mem.ticks=12000
    choose(env)
    assert e.field.committed
    env,g=flat()
    env.mem.ticks=8400
    g[k(0,1,3)]=6
    env.priv['ray']=dict(hit='block',type='coal_ore',distance=2.5)
    assert choose(env)=='equip_pickaxe'
    assert not env.expert.field.committed

def test_drops_and_occlusion():
    env,g=flat('torch')
    env.priv['entities']=[animal(1,'coal',3.)]
    assert ENTITY_CODES['coal']==19 and choose(env)=='forward'
    assert env.expert.route_phase=='拾取煤'
    env,g=flat('torch')
    for x in range(-3,4):
        for h in range(4):g[k(x,h,2)]=4
    g[k(0,1,3)]=6
    choose(env)
    assert 6 not in env.expert.field.places.values()
    assert 'exposed_ore' not in env.expert.step_note

def test_visible_ore_behind_requires_turn_before_swing():
    env,g=flat('torch')
    g[k(0,1,-3)]=6
    assert choose(env).startswith('turn_')
    assert env.expert.route_phase=='确认煤矿'
