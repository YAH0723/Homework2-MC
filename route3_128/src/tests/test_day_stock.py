"""Initial stock, observed recipe results, spare use and daylight boundaries."""
import pytest
from tests.test_field import flat, choose, k, animal
from mc_rl.macros import action_mask, MACRO_INDEX


def test_opening_materials_and_second_pick():
    env,g = flat()
    s = env.state
    s.update(log=3,wooden_pickaxe=0,wooden_sword=0,hand='air',planks=0,stick=0)
    env.tracker.collected['log']=3
    g[k(0,1,3)]=2
    env.priv['ray']=dict(type='log',hit='block',distance=2.5)
    assert choose(env)=='chop'
    g[k(0,1,3)]=1
    env.priv['ray']=None
    env.tracker.collected['log']=s['log']=4
    for _ in range(4):
        assert choose(env)=='craft_planks'
        s['log']-=1
        s['planks']+=4
    for _ in range(2):
        assert choose(env)=='craft_stick'
        s['planks']-=2
        s['stick']+=4
    assert choose(env)=='craft_table'
    s.update(planks=8,table_near=1)
    env.tracker.events['table_placed']=1
    assert choose(env)=='craft_sword'
    s.update(wooden_sword=1,planks=6,stick=7)
    assert choose(env)=='craft_pickaxe'
    s.update(wooden_pickaxe=1,planks=3,stick=5)
    assert action_mask(s)[MACRO_INDEX['craft_pickaxe']]
    assert choose(env)=='craft_pickaxe'
    # No inventory change after the second command. The batch remains open.
    assert choose(env)=='craft_pickaxe'
    assert env.expert.teacher.pick_target==2
    s.update(wooden_pickaxe=2,planks=0,stick=3)
    choose(env)
    assert env.expert.teacher.pick_target==1
    s.update(wooden_pickaxe=1,planks=3,stick=3)
    assert choose(env)!='craft_pickaxe'
    s.update(wooden_pickaxe=0)
    assert choose(env)=='craft_pickaxe'
    env.reset('survive_day',7778)
    assert env.expert.teacher.pick_target is None


def test_ready_does_not_end_day_early():
    env,g=flat()
    env.state.update(torch=4,meat=2,food=20,dirt=1)
    for tick in (9000,10800,11999):
        env.mem.ticks=tick
        assert choose(env)!='dig_down'
        assert not env.expert.field.committed
        assert env.expert.step_note['shelter_trigger']==12000
    env.mem.ticks=12000
    assert choose(env)=='dig_down'
    assert env.expert.field.committed


def test_rim_reserve_and_custom_deadline():
    env,g=flat()
    g[k(0,-2,0)]=1
    env.mem.ticks=11699
    choose(env)
    assert not env.expert.field.committed
    env.mem.ticks=11700
    choose(env)
    assert env.expert.field.committed
    env,g=flat()
    env.expert.shelter_tick=9300
    env.mem.ticks=9300
    choose(env)
    assert env.expert.field.committed


def opening(logs=3, tick=0, task='survive_day'):
    env,g=flat(task)
    env.mem.ticks=tick
    env.state.update(log=logs,wooden_pickaxe=0,wooden_sword=0,hand='air',planks=0,stick=0)
    env.tracker.collected['log']=logs
    return env,g


@pytest.mark.parametrize('tick',[0,3976,9300])
def test_materials_and_local_targets_not_clock(tick):
    env,g=opening(tick=tick)
    assert choose(env)=='craft_planks'
    assert env.expert.teacher.pick_target==1
    assert env.expert.step_note['spare_skipped']=='no_local_wood'
    env,g=opening(tick=tick)
    # A peripheral tree must be inspected even when no log is in front.
    g[k(-5,1,0)]=2
    assert choose(env).startswith('turn_')
    assert env.expert.view_hint==(-5,65,0) and env.expert.teacher.pick_target==2


def test_single_pick_recipe_keeps_stick_and_moves_on():
    env,g=opening()
    s=env.state
    for _ in range(3):
        assert choose(env)=='craft_planks'
        s['log']-=1
        s['planks']+=4
    assert choose(env)=='craft_stick'
    s.update(stick=4,planks=10)
    assert choose(env)=='craft_table'
    env.tracker.events['table_placed']=1
    s.update(planks=6,table_near=1)
    assert choose(env)=='craft_sword'
    s.update(wooden_sword=1,planks=4,stick=3)
    assert choose(env)=='craft_pickaxe'
    s.update(wooden_pickaxe=1,planks=1,stick=1)
    g[k(0,1,3)]=6
    env.priv['ray']=dict(type='coal_ore',hit='block',distance=2.5)
    assert choose(env)=='equip_pickaxe'
    s['hand']='wooden_pickaxe'
    assert choose(env)=='chop'
    s['coal']=1
    assert choose(env)=='craft_torch'
    env.reset('survive_day',7778)
    assert env.expert.teacher.pick_target is None


def test_real_material_not_lifetime_log_total():
    env,g=opening(1)
    env.tracker.collected['log']=5
    env.state['planks']=8
    assert choose(env)=='craft_planks'
    assert env.expert.teacher.pick_target==1
    env,g=opening(0)
    env.state.update(planks=12,stick=8)
    assert choose(env)=='craft_table'
    assert env.expert.teacher.pick_target==2


def test_new_crown_and_remembered_trunk_are_still_candidates():
    env,g=opening()
    g[k(0,2,4)]=3
    assert choose(env)!='craft_planks'
    assert env.expert.grove.lock[0]=='leaves'
    env.expert.grove.finish((0,4),'checked')
    assert choose(env)=='craft_planks'
    env,g=opening()
    g[k(0,1,4)]=2
    assert choose(env)!='craft_planks'
    env.state['yaw']=135.
    assert choose(env)!='craft_planks' and env.expert.grove.note['tree_source']=='memory'
    assert env.expert.teacher.pick_target==2


def test_dropped_item_before_workbench():
    env,g=opening()
    env.priv['entities']=[dict(name='log',dx=0.,dy=0.,dz=1.8,id=902)]
    assert choose(env)=='forward'
    assert env.expert.route_phase=='拾取原木'


def test_do_not_chop_the_only_rim_support_for_spare():
    env,g=opening()
    env.state.update(z=.12,yaw=-165.,pitch=-30.)
    g[k(0,-1,0)]=1
    g[k(0,-1,-1)]=2
    g[k(0,2,-2)]=3
    env.expert.grove.finish((0,-1),'trunk collected')
    assert choose(env)=='craft_planks'
    assert env.expert.terrain.rim==[(0,64,-1)]
    assert env.expert.teacher.pick_target==1


def test_insufficient_wood_allows_other_opportunities_and_resumes():
    env,g=opening(2)
    g[k(0,1,3)]=6
    env.priv['ray']=dict(type='coal_ore',hit='block',distance=2.5)
    assert choose(env) not in ('chop','craft_planks','equip_pickaxe')
    assert env.expert.step_note['wood_local_empty']
    g[k(0,1,3)]=2
    env.priv['ray']=dict(type='log',hit='block',distance=2.5)
    assert choose(env)=='chop'
    env,g=opening(1)
    env.priv.update(entities=[animal(11,'Cow')],ray=dict(type='Cow',id=11,hit='entity',distance=2.))
    assert choose(env)=='attack'
    env.mem.ticks=12000
    assert choose(env)=='dig_down'


def test_wood_lesson_keeps_searching():
    env,g=opening(1,task='wood')
    assert choose(env)=='forward'
    assert env.expert.route_phase=='找树'
