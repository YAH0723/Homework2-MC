"""Initial stock, observed recipe results, spare use and daylight boundaries."""
from tests.test_field import flat, choose, k
from mc_rl.macros import action_mask, MACRO_INDEX


def test_opening_materials_and_second_pick():
    env,g = flat()
    s = env.state
    s.update(log=3,wooden_pickaxe=0,wooden_sword=0,hand='air',planks=0,stick=0)
    env.tracker.collected['log']=3
    assert choose(env) != 'craft_planks'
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
