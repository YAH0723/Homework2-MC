import pytest
from tests.test_field import flat,k,choose

def landing():
    env,g=flat()
    e=env.expert
    env.state.update(y=62.)
    e.prev=dict(env.state,y=66.4)
    env.mem.ticks=8800
    env.mem.last_macro='turn_right_big'
    g[k(0,0,3)]=6
    choose(env)
    return env,g

def test_observation_after_landing_and_repeated_loss():
    env,g=landing()
    env.mem.ticks+=8
    env.state['life']=17.
    choose(env)
    guard=env.expert.guard
    assert guard.note['possible_fall'] and not guard.recent and not guard.hits
    assert env.expert.step_note.get('exposed_ore')
    env.state['life']=14.
    env.mem.ticks+=8
    choose(env)
    assert guard.note['mode']=='evade'

@pytest.mark.parametrize('change',['spikes','delay','moved','enemy','critical'])
def test_no_delayed_grace_when_unsafe(change):
    env,g=landing()
    env.mem.ticks+=16 if change=='delay' else 8
    env.state.update(life=8 if change=='critical' else 17.)
    if change=='spikes':g[k(1,0,0)]=12
    if change=='moved':env.state['x']+=1
    if change=='enemy':env.priv['entities']=[dict(name='Creeper',id=8,dx=0.,dy=0.,dz=2.)]
    choose(env)
    guard=env.expert.guard
    assert not guard.note.get('possible_fall') and guard.note.get('mode')=='evade'
