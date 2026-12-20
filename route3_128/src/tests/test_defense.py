"""All maps are synthetic. No development seed exceptions."""
import pytest
from tests.test_port20 import scene,k,choose
from mc_rl.teachers import TEACHERS
from mc_rl.macros import MACRO_INDEX,action_mask
from mc_rl.terrain import Terrain


def mob(name='Zombie',z=2,uid=33,dx=0):
    return dict(name=name,id=uid,dx=float(dx),dy=0.,dz=float(z))


def ready(task='survive_day',kind='Zombie'):
    env,g=scene(task)
    env.state.update(wooden_sword=1,wooden_pickaxe=1,hand='air')
    env.priv.update(entities=[mob(kind)],ray=dict(type=kind,id=33,distance=1.6,hit='entity'))
    return env,g


@pytest.mark.parametrize('task',list(TEACHERS)+['homing','cook','combat'])
@pytest.mark.parametrize('tick',[2450,13800])
def test_shared_defense_all_teachers(task,tick):
    env,g=ready(task)
    env.mem.ticks=tick
    e=env.expert
    assert choose(env)=='equip_sword'
    env.mem.ticks+=16
    env.state.update(hand='wooden_sword')
    assert choose(env)=='attack'
    assert e.guard.note['confirmed_ray'] and e.guard.note['id']==33
    assert action_mask(env.state)[MACRO_INDEX[e.last_intent]]


def test_obstruction_identity_and_shape():
    env,g=ready(kind='Skeleton')
    env.state['hand']='wooden_sword'
    g[k(0,1,1)]=4
    assert choose(env)!='attack'
    assert not env.expert.guard.visible
    g[k(0,1,1)]=1
    env.priv['ray']['id']=48
    assert choose(env)!='attack'
    env.priv.update(entities=[mob('Spider')],ray=None)
    assert choose(env)=='look_down'


@pytest.mark.parametrize('kind,d,life,sword,extra',[
    ('Creeper',2,20,1,[]),('Zombie',2,6,1,[]),('Skeleton',8,20,1,[]),
    ('Spider',2,20,0,[]),('Zombie',2,20,1,[mob('Skeleton',5,99)])])
def test_retreat_over_attack(kind,d,life,sword,extra):
    env,g=ready(kind=kind)
    env.state.update(life=life,wooden_sword=sword,hand='air')
    env.priv.update(entities=[mob(kind,d)]+extra,ray=None)
    e=env.expert
    assert choose(env) not in ('attack','equip_sword','chop','dig_down')
    assert e.guard.note['mode']=='evade' and e.guard.recent
    env.priv['entities']=[]
    env.mem.ticks+=8
    choose(env)
    assert e.guard.note['mode']=='evade'
    env.mem.ticks+=1650
    assert not e.guard.risk((.5,.5),env.mem.ticks)
    env.reset('wood',2001)
    assert not e.guard.recent and not e.guard.exits.path and e.guard.last_pos is None


def test_reacquire_no_blind_attack_and_lesson_resume():
    env,g=ready(task='wood')
    env.state['hand']='wooden_sword'
    assert choose(env)=='attack'
    env.mem.ticks+=16
    env.priv.update(entities=[],ray=None)
    assert choose(env)!='attack'
    env.mem.ticks+=320
    env.priv['ray']=dict(type='log',hit='block',distance=1.2)
    assert choose(env)=='chop' and env.expert.route_phase=='采木'


def test_unknown_mob_not_hostile_and_damage_has_no_hidden_attacker():
    env,g=ready(task='wood')
    env.priv.update(entities=[mob('mob')],ray=None)
    choose(env)
    assert not env.expert.guard.visible
    env.mem.ticks+=8
    env.state['life']=16
    choose(env)
    assert env.expert.guard.note['mode']=='evade' and env.expert.guard.last_pos is None
    assert env.expert.guard.exits.path


def test_air_then_shaft_has_priority():
    env,g=ready()
    env.state.update(air=260)
    assert choose(env)!='attack' and env.expert.teacher.plan=='优先换气与上岸'
    env,g=ready()
    e=env.expert
    env.state.update(life=7,dirt=1,hand='wooden_sword',sky=False)
    e.shaft_anchor=(.5,66,.5)
    for x,z in ((1,0),(-1,0),(0,1),(0,-1)):
        for y in (0,1):g[k(x,y,z)]=4
    assert choose(env)=='seal_above'


def test_low_health_does_not_wait_for_exit_when_ground_is_safe():
    env,g=scene('survive_day')
    # A safe shaft needs a solid subfloor, not just a one-block platform.
    for x in range(-1,2):
        for z in range(-1,2):
            for h in (-2,-3):g[k(x,h,z)]=4
    env.state.update(life=7)
    e=env.expert
    e.ground_search=3
    e.exit_origin=(.5,.5)
    e.exit_until=500
    assert choose(env)=='dig_down'


def test_search_can_go_around_dead_end_and_replan_on_failed_stride():
    env,g=scene('wood')
    e=env.expert
    s=env.state
    e.mem=env.mem
    for x in range(-2,3):
        for y in (0,1):g[k(x,y,2)]=4
        g[k(x,-1,-1)]=7
    e.grid=g
    e.terrain=Terrain(s,g)
    e.exit_origin=(.5,.5)
    e.exit_until=500
    ex=e.guard.exits
    ex.plan(e,s,'loop',None)
    assert len(ex.path)>=4
    assert all(e.terrain.stand(*c) for c in ex.path)
    for i in range(7):
        op=ex.step(e,s,'loop')
        env.mem.last_macro=op
        env.mem.ticks+=8
        if op.startswith('forward'):break
        assert op.startswith('turn_')
        s['yaw']+=(1 if 'right' in op else -1)*(60 if 'big' in op else 15)
    assert ex.pending
    ex.feedback(e,s)
    assert ex.fail and not ex.path


def test_known_danger_not_reentered_and_expires():
    env,g=scene('explore')
    e=env.expert
    e.guard.mark((.5,8.5),0)
    choose(env)
    assert e.guard.note['mode']=='evade'
    assert e.teacher.plan=='绕开最近受袭区域'
    assert e.guard.exits.path[-1][2]<0
    assert e.guard.risk((.5,8.5),1601)==0

