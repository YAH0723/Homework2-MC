"""Synthetic decision inputs. No replay outcome is treated as an independent game."""
import pytest
from tests.test_field import flat, choose, k, animal
from tests.test_day_stock import opening
from mc_rl.macros import action_mask, MACRO_INDEX, expand


def step(env):
    op = choose(env)
    assert action_mask(env.state)[MACRO_INDEX[op]]
    env.mem.ticks += 8*len(expand(op,env.state,8))
    env.state['ticks'] = env.mem.ticks
    return op


def cow(env, uid=11, z=2.):
    env.priv.update(entities=[animal(uid,'Cow',z)],
                    ray=dict(type='Cow',hit='entity',id=uid,distance=z))


@pytest.mark.parametrize('stock,expected', [
    (dict(coal=1,stick=1), 'craft_torch'),
    (dict(coal=1,planks=2), 'craft_stick'),
    (dict(coal=1,log=1), 'craft_planks'),
    (dict(coal=1), 'chop'),
])
def test_materials_before_replacing_tools(stock,expected):
    env,g=opening(0)
    env.state.update(stock)
    g[k(0,1,3)]=2
    env.priv['ray']=dict(type='log',hit='block',distance=2.5)
    assert step(env)==expected


@pytest.mark.parametrize('task',['survive_day','torch'])
def test_coal_pickup_needs_no_pick_and_no_hazardous_walk(task):
    env,g=opening(0,task=task)
    env.priv['entities']=[dict(animal(33,'coal'),item=True)]
    assert step(env)=='forward'
    assert env.expert.route_phase=='拾取煤'
    g[k(0,-1,1)]=8
    assert step(env) not in ('forward','forward_jump','sprint_jump','chop')


@pytest.mark.parametrize('task',['survive_day','hunt','eat'])
def test_meat_pickup_needs_no_sword(task):
    env,g=opening(0,task=task)
    env.priv['entities']=[animal(33,'beef')]
    assert step(env)=='forward'
    assert env.expert.prey_id==33 and env.expert.route_phase=='拾取'


def test_dinner_before_known_seam_then_resume():
    env,g=flat()
    cow(env)
    g[k(1,1,4)]=6
    assert step(env)=='attack'
    assert env.expert.field.seams
    env.state.update(meat=1,beef=1)
    cow(env,12)
    assert step(env)!='attack'
    assert env.expert.prey is None and '煤' in env.expert.route_phase


def test_two_logs_make_sword_before_same_cow_despite_second_target():
    env,g=opening(2)
    s=env.state
    cow(env,11,3)
    for j in range(2):
        assert step(env)=='craft_planks'
        s.update(log=1-j,planks=4+4*j)
        env.priv['entities'].append(animal(12,'Cow'))
        env.priv['ray']=dict(type='Cow',id=12,distance=2.,hit='entity')
    assert step(env)=='craft_stick'
    s.update(planks=6,stick=4)
    assert step(env)=='craft_table'
    s.update(planks=2,table_near=1)
    env.tracker.events['table_placed']=1
    assert step(env)=='craft_sword'
    s.update(wooden_sword=1,hand='wooden_sword',planks=0,stick=3)
    assert step(env)!='attack' and env.expert.prey_id==11
    cow(env)
    assert step(env)=='attack'


@pytest.mark.parametrize('task',['hunt','eat'])
def test_preparation_keeps_the_first_lead_and_follows_after_break(task):
    env,g=opening(0,task=task)
    cow(env,11,3)
    step(env)
    cow(env,12)
    step(env)
    env.state.update(wooden_sword=1,hand='wooden_sword')
    assert step(env)!='attack' and env.expert.prey_id==11
    env.state.update(wooden_sword=0,hand='air')
    cow(env)
    assert step(env)=='attack' and env.expert.prey_id==11


def test_ambiguous_ray_cannot_authorize_attack():
    env,g=flat()
    cow(env)
    assert step(env)=='attack'
    env.priv['entities'].append(animal(12,'Cow',1.9))
    del env.priv['ray']['id']
    assert step(env)!='attack' and env.expert.prey_id==11
    env.priv['ray']['id']=11
    assert step(env)=='attack'


def test_real_swings_only_recheck_same_position():
    env,g=flat()
    cow(env)
    for _ in range(7):
        assert step(env)=='attack'
        env.mem.last_macro='turn_left'
    assert [step(env) for _ in range(6)]==['attack']*6
    assert step(env)=='back'
    assert env.expert.prey_id==11 and env.expert.step_note['hunt_reposition']==11
    cow(env,11,2.6)
    assert step(env)=='attack'


def test_no_backing_up_into_lava():
    env,g=flat()
    cow(env)
    for _ in range(6):
        step(env)
    g[k(0,-1,-1)]=8
    assert step(env)!='back'


def test_pause_for_food_then_resume_lock():
    env,g=flat()
    cow(env)
    assert step(env)=='attack'
    env.state.update(meat=1,chicken=1,food=6,hand='chicken')
    assert step(env)=='eat'
    env.state.update(meat=0,chicken=0,food=10,hand='wooden_sword')
    assert step(env)=='attack' and env.expert.prey_id==11


def test_recipe_receipts_are_from_actions_not_proposals():
    env,g=opening(3)
    for _ in range(5):
        assert step(env)=='craft_planks'
        env.mem.last_macro='sneak'
    assert step(env)==step(env)=='craft_planks'
    assert step(env)!='craft_planks'
    env.state.update(log=2,planks=4)
    assert step(env)=='craft_planks'
    assert not env.expert.feedback.failures


def test_dusk_blocks_missing_torch_receipt_then_moves_from_failed_dig():
    env,g=flat()
    env.mem.ticks=12000
    env.state.update(coal=1,stick=1,dirt=1)
    assert [step(env) for _ in range(5)]==['craft_torch']*2+['dig_down']*3
    assert step(env)!='dig_down'
    assert (0,64,0) in env.expert.field.failed_digs
    assert step(env) not in ('dig_down','craft_torch')
    env.state.update(z=2.5)
    for _ in range(5):
        op=step(env)
        if op=='dig_down':break
    assert op=='dig_down' and env.expert.shaft_anchor[2]==2.5


def test_feedback_released_when_sealed_and_on_reset():
    env,g=flat()
    env.mem.ticks=12000
    s=env.state
    s.update(coal=1,stick=1,dirt=1)
    assert step(env)==step(env)=='craft_torch'
    assert step(env)=='dig_down' and env.expert.feedback.blocked('craft_torch')
    s.update(y=61.,sky=0,sealed=1)
    assert step(env)=='craft_torch'
    env.reset('survive_day',822001)
    assert not env.expert.feedback.failures and not env.expert.field.failed_digs
    assert env.expert.field.defer_lighting is None


def test_detour_has_time_to_complete_turn_and_first_stride():
    env,g=flat()
    cow(env)
    env.priv['entities'].append(animal(12,'Cow',2.4))
    del env.priv['ray']['id']
    assert step(env).startswith('turn_')
    e=env.expert
    assert e.escape_until > env.mem.decisions and e.prey_id==11
    env.state['yaw']=e.escape_yaw
    env.priv.update(entities=[],ray=None)
    assert step(env)=='forward' and e.prey_id==11


def test_local_tree_before_chasing_an_out_of_reach_cow():
    env,g=opening(0)
    cow(env,11,5)
    env.priv["entities"][0]["dx"]=2.4
    g[k(0,1,2)]=2
    env.priv['ray']=dict(hit='block',type='log',distance=2.)
    assert step(env)=='chop'
    assert env.expert._preparation[1][2]==11
    env.priv.update(ray=None,entities=[])
    env.state.update(wooden_sword=1,planks=3,stick=3,table_near=1)
    env.tracker.events['table_placed']=1
    assert step(env)=='craft_pickaxe'
    env.state.update(wooden_pickaxe=1,planks=0,stick=1)
    step(env)
    assert env.expert.prey_id==11


def test_unresponsive_equip_cannot_prevent_strike_or_retarget():
    env,g=flat()
    cow(env)
    env.state.update(hand='air')
    assert step(env)==step(env)=='equip_sword'
    assert step(env)=='attack' and env.expert.prey_id==11


def test_pitch_alignment_miss_is_not_repeated_levelling():
    env,g=flat()
    env.state['pitch']=30.
    env.priv.update(entities=[animal(11,'Cow')],ray=None)
    op=step(env)
    assert env.expert.prey_id==11
    assert op not in ('look_level','look_down','attack')
    assert env.expert.escape_until>env.mem.decisions
