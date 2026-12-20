"""Controllers are per episode. Regression: a stalk is not an exploration stall."""
import pytest
from mc_rl.teachers import TEACHERS
from mc_rl.macros import MACRO_INDEX,action_mask
from mc_rl.tasks import TASKS
from tests.test_teacher_pilot import setup_route


def test_independent_registration_and_reset():
    assert len(set(TEACHERS.values())) == 10
    assert set(TEACHERS)=={t.name for t in TASKS}
    env=setup_route('hunt')
    e=env.expert
    for name in list(TEACHERS)+['eat','eat']:
        old=e.teacher
        e.prey=('Cow',(0.,0.,1.))
        e.hunt_steps=17
        e.recovery_anchor=(0.,0.)
        e.queue.append('turn_right')
        env.reset(name,98125)
        assert type(e.teacher) is TEACHERS[name] and e.teacher is not old
        assert e.prey is None and e.recovery_anchor is None and not e.queue
        assert e.hunt_steps==0 and e.teacher.plan==''
        cmd=e.act(env.state,{},env.mem,env.tracker)
        assert e.teacher.plan and action_mask(env.state)[MACRO_INDEX[cmd]]


def hunting(task):
    env=setup_route(task)
    env.state.update(wooden_sword=1,hand='wooden_sword',yaw=0.,pitch=0.,air=300.,wooden_pickaxe=1)
    env.priv=dict(entities=[dict(name='Cow',dx=0.,dy=0.,dz=2.,id=41)],
                  ray=dict(type='Cow',id=41,distance=2.))
    return env


def choose(env):
    m=env.expert.act(env.state,env.priv,env.mem,env.tracker)
    env.mem.last_macro=m
    env.mem.decisions+=1
    return m


@pytest.mark.parametrize('task',['hunt','eat','survive_day'])
def test_stalk_survives_local_loop_and_hazard_pause(task):
    env=hunting(task)
    e=env.expert
    assert choose(env)=='attack'
    e.track.update=lambda *args:'连续 12 步未离开约两格范围'
    e.escape_yaw=90
    e.escape_until=50
    assert choose(env)=='attack' and e.prey_id==41
    env.state['air']=272
    for _ in range(21):assert choose(env)=='forward_jump'
    assert e.hunt_steps==2 and e.prey_id==41
    env.state['air']=300
    assert choose(env)=='attack' and e.hunt_steps==3
    assert e.prey_id==41 and e.recovery_anchor is None


def test_inventory_priority_over_old_navigation():
    env=hunting('eat')
    e=env.expert
    e.recovery_anchor=(.5,.5)
    e.looks=7
    env.state.update(food=18,meat=1,beef=1)
    assert choose(env)=='equip_meat'
    env.state['hand']='beef'
    assert choose(env)=='eat'


def test_visible_log_and_ore_do_not_trigger_random_relocation():
    for task,block,phase in [('wood','log','采木'),('torch','coal_ore','采煤')]:
        env=setup_route(task)
        env.state.update(wooden_pickaxe=1,hand='air' if task=='wood' else 'wooden_pickaxe')
        env.priv={'ray':dict(type=block,distance=1.8)}
        env.expert.escape_yaw=180
        env.expert.looks=7
        assert choose(env)=='chop' and env.expert.route_phase==phase


def test_day_clock_not_paused_by_hunt_or_ordinary_loop():
    env=hunting('survive_day')
    assert choose(env)=='attack'
    env.mem.ticks=12000
    env.expert.track.update=lambda *args:'repeat'
    assert choose(env)=='equip_pickaxe'
    env.state['hand']='wooden_pickaxe'
    assert choose(env)=='dig_down'
