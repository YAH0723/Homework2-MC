"""Independent scripted states and paired day teachers. No real-world launches."""
import pytest
import numpy as np
from mc_rl.features import task_of_vectors
from tests.test_field import flat, animal, k
from tests.test_day_stock import opening
from tests.test_teacher_priorities import cow, step

DAYS=('nightfall','survive_day')


def test_shared_schedule_distinct_task_metadata():
    a,b=[flat(task)[0] for task in DAYS]
    assert type(a.expert.teacher).choose is type(b.expert.teacher).choose
    assert a.expert.teacher is not b.expert.teacher
    assert (a.task.horizon,b.task.horizon)==(16000,24000)
    assert a.task.success_key=='night' and b.task.success_key=='t24000'
    raw={'pov':np.full((128,128,3),9,dtype=np.uint8)}
    ab=[e.observation(raw) for e in (a,b)]
    assert a.state['view_brightness']==b.state['view_brightness']
    assert np.array_equal(ab[0]['mask'],ab[1]['mask'])
    assert list(task_of_vectors(np.stack([o['vec'] for o in ab])))==[a.task_index,b.task_index]
    assert a.task_index!=b.task_index


@pytest.mark.parametrize('tick',[0,2399,6000,6200,7400,7500,9699,9700,10499,10500,11000,11999,12000,12599])
def test_safe_day_has_one_clock(tick):
    ways=[]
    for task in DAYS:
        env,g=flat(task)
        env.mem.ticks=tick
        env.state.update(torch=4,meat=2,food=20,dirt=1)
        env.tracker.events['table_placed']=1
        env.tracker.collected['log']=4
        op=step(env)
        assert env.expert.step_note['shelter_trigger']==12000
        assert (op=='dig_down')==(tick>=12000)
        ways.append(op)
    assert ways[0]==ways[1]


@pytest.mark.parametrize('scenario',['spare','urgent','drop','mob','seen','water','ore','low','rim'])
def test_hazards_preparation_and_nearby_opportunities(scenario):
    decisions=[]
    for name in DAYS:
        env,g=opening(3,7500,name)
        s=env.state
        if scenario=='urgent':s['life']=8
        if scenario=='drop':env.priv['entities']=[animal(3,'coal')]
        if scenario=='mob':env.priv['entities']=[animal(3,'Creeper')]
        if scenario=='seen':
            s['log']=env.tracker.collected['log']=2
            cow(env)
        if scenario=='water':
            g[k(0,0,0)]=g[k(0,1,0)]=7
            s['air']=22
        if scenario=='ore':
            s.update(wooden_pickaxe=1,wooden_sword=1,hand='wooden_pickaxe')
            g[k(0,1,3)]=6
            env.priv['ray']=dict(type='coal_ore',hit='block',distance=2.5)
        if scenario=='low':
            env.mem.ticks=11200
            s['life']=15
        if scenario=='rim':
            env.mem.ticks=11700
            g[k(0,-2,0)]=1
        op=step(env)
        e=env.expert
        decisions.append((op,e.route_phase,e.field.committed,e.teacher.pick_target))
        if scenario in ('urgent','low','rim'):assert e.field.committed
        if scenario=='water':assert op=='forward_jump'
        if scenario=='ore':assert op=='chop'
        if scenario in ('seen','spare'):assert op=='craft_planks'
    assert decisions[0]==decisions[1]


@pytest.mark.parametrize('name',DAYS)
def test_interruption_hold_through_new_hunt_cutoff_then_protect(name):
    env,g=flat(name)
    env.mem.ticks=10496
    cow(env)
    assert step(env)=='attack'
    cow(env,12,1.5)
    env.priv['entities'].append(animal(11,'Cow'))
    assert step(env)!='attack' and env.expert.prey_id==11
    env.mem.ticks=12000
    assert step(env)=='dig_down' and env.expert.prey_id is None


def test_explore_only_brief_safe_recovery_and_distance():
    e,g=flat('explore')
    e.state.update(dist=29.,life=17.,food=20.)
    assert step(e)=='sneak'
    e.mem.ticks+=96
    assert step(e)=='forward'
    e,g=flat('explore')
    step(e)
    e.state.update(dist=14.,z=14.5,yaw=180.)
    e.tracker.max_dist=20
    e.expert.lane=180.
    assert step(e).startswith('turn_')
    assert abs(e.expert.lane)<1.


def test_wood_after_log3_still_picks_up_independent_drop():
    env,g=opening(3,task='wood')
    env.tracker.done.update(log1=10,log3=40)
    env.priv['entities']=[animal(33,'log2')]
    assert step(env)=='forward' and env.expert.route_phase=='拾取原木'
    assert env.expert.step_note['pending_skills']==['log5']
    env.state['log']+=1
    step(env)
    assert env.expert.pickup is None


@pytest.mark.parametrize('task',['craft','tools'])
def test_log3_is_not_inferred_from_planks(task):
    e,g=opening(2,task=task)
    e.state.update(planks=12,log=0)
    g[k(0,1,2)]=2
    e.priv['ray']=dict(type='log',hit='block',distance=1.6)
    assert step(e)=='chop'


def test_partial_craft_finishes_missing_stick_after_student_placement():
    e,g=opening(3,task='craft')
    e.state.update(planks=4,log=0)
    e.tracker.collected['planks']=8
    e.tracker.events['table_placed']=1
    assert step(e)=='craft_stick'


def test_tools_confirm_hold_then_pick_after_switch():
    e,g=opening(3,task='tools')
    e.state.update(log=0,planks=3,stick=2,table_near=1,wooden_sword=1)
    e.tracker.events['table_placed']=1
    assert step(e)=='equip_sword'
    e.tracker.events['hold_sword']=1
    assert step(e)=='craft_pickaxe'


@pytest.mark.parametrize('task',['hunt','eat'])
def test_sword_needs_only_two_logs_without_log3_objective(task):
    e,g=opening(2,task=task)
    cow(e)
    assert step(e)=='craft_planks'
    assert e.expert._preparation[1][2]==11


def test_hunt_full_chain_health_and_remaining_meat():
    e,g=flat('hunt')
    e.tracker.collected['meat']=1
    e.tracker.done['meat1']=500
    e.state.update(meat=1,beef=1,hand='beef',food=12,life=13)
    assert step(e)=='eat'
    assert e.expert.step_note['pending_skills']==['meat3']
    assert not e.expert.step_note['end_checks']['healthy']
    e.state.update(meat=0,beef=0,hand='wooden_sword',food=18,life=14)
    cow(e)
    assert step(e)=='attack'
    assert e.expert.step_note['end_checks']['healthy']


def test_no_food_burn_after_failed_eat():
    e,g=flat('eat')
    e.state.update(food=18,meat=1,chicken=1,hand='chicken')
    assert step(e)==step(e)=='eat'
    assert step(e)=='sneak' and not e.tracker.events.get('ate')


def test_prefer_three_before_first_dig_but_never_lose_safe_cover():
    e,g=opening(0,task='shelter')
    g[k(0,-3,0)]=5
    assert step(e)!='dig_down' and e.expert.step_note['prefer_three']
    assert not e.expert.shaft_anchor
    e,g=opening(0,tick=1900,task='shelter')
    g[k(0,-3,0)]=5
    assert step(e)=='dig_down'


def test_sealed_does_not_mean_400_ticks():
    e,g=flat('shelter')
    e.expert.shaft_anchor=(.5,67.,.5)
    e.tracker.done.update(dig1=16,dig2=24,dig3=48,sealed=96)
    e.state.update(sealed=1,sky=0)
    e.tracker.sealed_ticks=392
    assert step(e)=='sneak'
    assert e.expert.step_note['pending_skills']==['stay']


def test_early_coal_preserved_while_making_pick():
    e,g=opening(3,task='torch')
    e.state.update(coal=1,stick=1)
    assert step(e)=='craft_planks'
    assert 'pickaxe' in e.expert.step_note['pending_skills']


def test_dont_keep_placing_torches_if_cobble_missing():
    e,g=flat('torch')
    e.state.update(coal=1,stick=1,hand='wooden_pickaxe')
    g[k(0,1,2)]=5
    e.priv['ray']=dict(type='stone',hit='block',distance=1.5)
    assert step(e)=='chop'
    e.tracker.collected['cobblestone']=1
    assert step(e)=='craft_torch'
    e.state.update(torch=4,coal=0,stick=0)
    assert step(e)=='place_torch'
    e,g=flat('torch')
    e.state.update(torch=3,hand='wooden_pickaxe')
    e.tracker.events['torch_placed']=1
    g[k(0,1,2)]=5
    e.priv['ray']=dict(type='stone',hit='block',distance=1.5)
    assert step(e)=='chop'


@pytest.mark.parametrize('name',DAYS)
def test_low_food_before_hunt_and_actual_meal_in_shaft(name):
    e,g=flat(name)
    e.mem.ticks=9300
    e.state.update(wooden_sword=1,hand='beef',meat=1,beef=1,food=16)
    cow(e)
    assert step(e)=='eat'
    e.mem.ticks=13500
    e.expert.shaft_anchor=(.5,67.,.5)
    e.state.update(sky=0,sealed=1)
    assert step(e)=='eat'


@pytest.mark.parametrize('name',DAYS)
def test_risk_reserve_has_priority_over_full_stock(name):
    e,g=flat(name)
    e.state.update(torch=4,meat=2,food=20,life=14)
    e.mem.ticks=10900
    g[k(0,-2,0)]=7
    op=step(e)
    assert e.expert.field.committed and e.expert.step_note['shelter_trigger']==10900
    assert op!='dig_down'


def test_wet_rock_cannot_be_mined_for_an_optional_point():
    e,g=flat('torch')
    e.state.update(coal=1,stick=1,hand='wooden_pickaxe')
    g[k(0,1,2)]=5
    g[k(1,1,2)]=8
    e.priv['ray']=dict(type='stone',hit='block',distance=1.5)
    assert step(e)!='chop'


def test_recover_missing_hold_before_ending_tools():
    e,g=opening(3,task='tools')
    e.tracker.events['table_placed']=1
    e.state.update(wooden_pickaxe=1,wooden_sword=1,hand='wooden_pickaxe')
    assert step(e)=='equip_sword'


@pytest.mark.parametrize('name',['hunt','explore'])
def test_no_end_health_pause_near_timeout(name):
    e,g=flat(name)
    e.state.update(life=12,dist=28,food=20)
    e.tracker.collected['meat']=1
    e.mem.ticks=e.task.horizon-80
    assert step(e)!='sneak'


def test_rejected_low_food_is_not_a_false_fed_receipt():
    e,g=flat('eat')
    e.state.update(food=12,hand='beef',beef=1,meat=1)
    assert step(e)=='eat'
    assert not e.expert.step_note['end_checks']['fed']
    assert not e.tracker.events.get('ate')
