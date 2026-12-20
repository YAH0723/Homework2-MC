"""Real height sequences on synthetic terrain, plus observed-only ore recall."""
import pytest
from tests.test_field import flat,k,choose

def descent(heights,loss,late=False,change=None):
    env,g=flat()
    env.state.update(y=heights[0],life=20.,food=20.)
    env.expert.prev=dict(env.state)
    g[k(0,0,3)]=6
    for j,y in enumerate(heights[1:]):
        env.mem.ticks+=8
        env.state['y']=y
        if j==len(heights)-2:
            if change=='enemy':env.priv['entities']=[dict(name='Creeper',id=8,dx=0.,dy=0.,dz=2.)]
            if change=='spike':g[k(0,0,1)]=12
            if change=='gap':env.mem.ticks+=24
            if change=='water':g[k(0,-1,0)]=7
            if not late:env.state['life']-=loss
        choose(env)
    if late:
        env.mem.ticks+=8
        env.state['life']-=loss
        choose(env)
    return env

@pytest.mark.parametrize('heights,loss',[([63.,60.305,59.],1),([83.,80.89,74.416,73.],7)])
@pytest.mark.parametrize('late',[True,False])
def test_split_falls(heights,loss,late):
    env=descent(heights,loss,late)
    e=env.expert
    assert not e.guard.recent and not e.guard.hits
    assert e.guard.note['possible_fall'] and e.guard.note['fall_height']==heights[0]-heights[-1]
    assert e.step_note.get('exposed_ore')
    env.state['life']-=1
    env.mem.ticks+=8
    choose(env)
    assert e.guard.note.get('mode')=='evade'

@pytest.mark.parametrize('heights,loss,change',[
    ([63.,60.305,59.],1,'enemy'),([63.,60.305,59.],1,'spike'),
    ([63.,60.305,59.],1,'gap'),([63.,60.305,59.],1,'water'),
    ([63.,60.305,59.],6,None),([80.,72.9,65.],10,None),
    ([63.,60.3,60.3,59.],1,None),([63.,60.3,61.2,60.],1,None),
    ([63.,61.,60.,59.],1,None)])
def test_do_not_merge_steps_or_discard_threats(heights,loss,change):
    env=descent(heights,loss,change=change)
    assert not env.expert.guard.note.get('possible_fall')
    if change!='water':assert env.expert.guard.note.get('mode')=='evade'

def test_record_during_real_threat_return_to_view_then_require_ray():
    env,g=flat()
    env.mem.ticks=1200
    g[k(0,0,3)]=6
    env.priv['entities']=[dict(name='Creeper',id=1,dx=0.,dy=0.,dz=2.)]
    choose(env)
    e=env.expert
    assert e.guard.note['mode']=='evade'
    assert (0,64,3) in e.field.seams
    env.priv['entities']=[]
    g[k(0,0,3)]=1
    env.state.update(z=-15.5)
    env.mem.ticks=1500
    choose(env)
    assert 'ore_return' not in e.step_note
    env.state['z']=-13.9  # Last free-travel stride actually advanced.
    env.mem.ticks=2800
    assert choose(env)=='forward'
    assert e.step_note['ore_return']==(0,64,3)
    env.state['z']=.5
    env.mem.ticks+=8
    g[k(0,0,3)]=6
    assert choose(env)!='chop'
    assert e.step_note['ore_reacquired']==(0,64,3)
    env.priv['ray']=dict(hit='block',type='coal_ore',distance=2.6)
    env.mem.ticks+=8
    assert choose(env)=='equip_pickaxe'
    env.state['hand']='wooden_pickaxe'
    env.mem.ticks+=16
    assert choose(env)=='chop'
    env.state['coal']=1
    env.mem.ticks+=48
    choose(env)
    assert not e.field.seams

def test_no_hidden_memory_and_no_blind_mining():
    env,g=flat()
    g[k(0,0,3)]=6
    for x in range(-3,4):
        for y in range(4):g[k(x,y,2)]=4
    choose(env)
    e=env.expert
    assert not e.field.seams
    for x in range(-3,4):
        for y in range(4):g[k(x,y,2)]=1
    env.mem.ticks+=8
    choose(env)
    assert e.field.seams
    g[k(0,0,3)]=1
    for _ in range(6):
        env.mem.ticks+=8
        assert choose(env)!='chop'
    assert not e.field.seams

def test_shelter_deadline_preempts_recall_and_reset_clears():
    env,g=flat()
    g[k(0,0,3)]=6
    choose(env)
    assert env.expert.field.seams
    g[k(0,0,3)]=1
    env.mem.ticks=12000
    choose(env)
    assert env.expert.field.committed and not env.expert.step_note.get('ore_return')
    env.reset('survive_day',90901)
    assert not env.expert.field.seams

def test_return_around_a_persistent_obstruction_not_through_lava():
    env,g=flat()
    env.mem.ticks=1000
    g[k(0,0,3)]=6
    choose(env)
    g[k(0,0,3)]=1
    env.state['z']=-16.5
    g[k(0,-1,1)]=8
    env.mem.ticks+=8
    assert choose(env) not in ('forward','forward_jump','sprint_jump','chop')
    assert env.expert.step_note.get('ore_return')
    env.mem.ticks+=208
    choose(env)
    assert env.expert.step_note['ore_abandoned']==(0,64,3)
    assert not env.expert.field.seams
