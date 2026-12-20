"""No actual game required. Catch repeated turns and unintended unsafe crossings."""
import numpy as np
import pytest
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.privileged import GRID_CELLS,grid_index

TURNS={'turn_right_big':60,'turn_left_big':-60,'turn_right':15,'turn_left':-15}

def ring(material=7):
    env=TaskEnv(make_base_factory('mock'),expert=Expert(),pov_size=128)
    env.reset('torch',904)
    env.state.update(x=.5,z=.5,y=64.,pitch=0.,yaw=0.,air=300)
    g=np.ones(GRID_CELLS,dtype=np.int8)
    for x in range(-9,10):
        for z in range(-9,10):
            g[grid_index(x,-1,z)]=4 if (x==0 and z==0) or x>=3 else material
    env.priv=dict(grid=g,entities=[],ray=None)
    env.expert.looks=5
    env.expert.escape_yaw=90.
    env.expert.escape_until=12
    return env

def step(env):
    action=env.expert.act(env.state,env.priv,env.mem,env.tracker)
    env.mem.last_macro=action
    env.mem.decisions+=1
    env.state['yaw']+=TURNS.get(action,0)
    return action

def test_goal_survives_contact_with_water_then_inland():
    env=ring()
    for _ in range(5):
        if step(env)=='forward_jump':break
    e=env.expert
    assert e.route_phase=='主动涉水' and e.shore_goal[0]>=3.
    target=e.shore_goal
    env.state['x']+=1.
    env.priv['grid'][grid_index(0,0,0)]=7
    # Simulated east-only drift after a diagonal jump may require a correction.
    for _ in range(4):
        cmd=step(env)
        assert e.swimming and e.shore_goal==target and e.recovery_anchor is None
        if cmd=='forward_jump':break
        assert cmd in TURNS
    assert cmd=='forward_jump'

@pytest.mark.parametrize('material',[1,8])
def test_cliff_or_lava_is_never_a_crossing(material):
    env=ring(material)
    for _ in range(12):
        assert step(env) not in ('forward','forward_jump','sprint_jump','back')

def test_repeat_alarm_changes_the_attempt_and_uses_real_displacement():
    env=ring(4)
    e=env.expert
    moves=[]
    for _ in range(14):
        if step(env) in ('forward','forward_jump','back'):moves.append(env.state['yaw']%360)
    assert len(moves)>=2 and len(set(moves))>=2
    assert e.recovery_anchor==(.5,.5) and e.recovery_level>=2
    env.state['x']+=4.3
    step(env)
    assert e.recovery_anchor is None and not e.failed_bearings
