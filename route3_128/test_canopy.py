import pytest
from tests.test_field import flat,k,choose
from mc_rl.terrain import Terrain
from mc_rl.canopy import check_path
from mc_rl.day_safety import safe_motion
from mc_rl.macros import expand

def tree(task='eat'):
    env,g=flat(task)
    g.fill(1)
    g[k(0,-1,0)]=3
    s=env.state
    s.update(x=.5,y=64.,z=.5,yaw=0.,pitch=90.,hand='air')
    env.priv['ray']=dict(hit='block',type='leaves',distance=1.62)
    e=env.expert
    e.grid=g
    e.terrain=Terrain(s,g)
    e.recovery_anchor=(.5,.5)
    e.still=6
    e.descent.holds=2
    e.mem=env.mem
    return env,g,e,s

def test_short_hit_then_require_new_support():
    env,g,e,s=tree()
    g[k(0,-2,0)]=3
    e.descent.until=64
    assert choose(env)=='attack'
    assert len([a for a in expand('attack',s,8) if a.get('attack')])==1
    s['y']-=1
    g[k(0,-2,0)]=1
    assert choose(env) not in ('attack','dig_down','chop')

@pytest.mark.parametrize('material',[0,1,7,8,12])
def test_no_blind_descent(material):
    env,g,e,s=tree()
    g[k(0,-2,0)]=material
    assert e.descent.dig(e,s,env.priv) is None

@pytest.mark.parametrize('change',['not_centered','ray','behind','mob','shaft'])
def test_dig_guard(change):
    env,g,e,s=tree()
    g[k(0,-2,0)]=4
    if change=='not_centered':s['x']=.92
    elif change=='ray':env.priv['ray']=None
    elif change=='behind':env.priv['ray']['distance']=1
    elif change=='mob':env.priv['ray']['hit']='entity'
    else:e.shaft_anchor=(0,64,0)
    assert not e.descent.choose(e,s,env.priv)

def test_lower_first_then_recheck():
    env,g,e,s=tree()
    s['pitch']=0
    for n in (1,2,3):g[k(0,-2,n)]=4
    g[k(0,-2,0)]=4
    assert e.descent.choose(e,s,env.priv)=='forward'
    g[k(0,-1,1)]=8
    assert not check_path(e.terrain,s,0,False)
    assert safe_motion(e,s,'forward')!='forward'

def test_leaf_shelf_and_void():
    env,g,e,s=tree()
    s.update(z=.81,pitch=0.)
    g[k(0,-1,0)]=1
    for z in (1,2,3):g[k(0,-1,z)]=3
    g[k(0,0,2)]=3
    e.terrain=Terrain(s,g)
    assert e.terrain.rim
    assert check_path(e.terrain,s,0,True)
    g[k(0,-1,3)]=1
    assert not check_path(e.terrain,s,0,True)

def test_anchor_retired_and_reset():
    env,g,e,s=tree()
    e.descent.holds=0
    def isolated(*args):
        e.teacher.plan='test'
        return e.note('脱困','test','sneak')
    e.teacher.choose=isolated
    assert [choose(env) for i in range(3)]==['sneak','sneak','turn_right_big']
    assert e.recovery_anchor is None
    env.reset('torch',222212)
    assert e.descent.holds==0 and not e.descent.recent

def test_shelter_wait_not_counted():
    env,g,e,s=tree('shelter')
    e.mem.last_macro='sneak'
    for i in range(6):e.descent.observe(e,s,s,'庇护')
    assert e.descent.holds==0

def test_predict_stop_before_safety_end():
    env,g,e,s=tree()
    # A low patch at 2.3 does not mean the walk lands there at 1.7.
    s.update(z=.85,pitch=0)
    for n in (1,2):g[k(0,-1,n)]=3
    g[k(0,-2,3)]=4
    assert check_path(e.terrain,s,0,False)==(0,64,2)
    g[k(0,-2,3)]=8
    assert not check_path(e.terrain,s,0,False)

def test_release_after_stride_and_avoid_immediate_return():
    env,g,e,s=tree()
    s.update(pitch=0.)
    for n in (1,2,3):g[k(0,-1,n)]=3
    assert e.descent.choose(e,s,env.priv)=='forward'
    old=dict(s)
    s['z']+=1.47
    env.mem.last_macro='forward'
    env.mem.ticks=8
    e.descent.observe(e,s,old,'主动下树')
    assert not e.recovery_anchor and e.descent.cooldown>8
    assert not e.descent.choose(e,s,env.priv)
    s['z']+=.26
    s['yaw']=180.
    e.terrain=Terrain(s,g)
    e.descent.holds=2
    g[k(0,-1,1)]=3
    assert e.descent.choose(e,s,env.priv)!='forward'

def test_log_checked_independently():
    env,g,e,s=tree()
    g[k(0,-1,0)]=2
    env.priv['ray']['type']='log'
    assert not e.descent.dig(e,s,env.priv)
    g[k(0,-2,0)]=2
    assert e.descent.dig(e,s,env.priv)=='chop'

def test_follow_two_verified_layers_then_stop():
    env,g,e,s=tree()
    e.descent.until=128
    g[k(0,-2,0)]=3
    g[k(0,-3,0)]=4
    assert choose(env)=='attack'
    assert e.step_note['tree_cut']==(0,63,0)
    # Supply a new observation as if the first thin block had broken.
    s['y']-=1
    env.mem.ticks+=16
    g[k(0,-2,0)]=4
    assert choose(env)=='attack'
    assert e.step_note['tree_cut']==(0,62,0)
    s['y']-=1
    env.mem.ticks+=16
    g[k(0,-1,0)]=4
    env.priv['ray']=dict(hit='block',type='dirt',distance=1.62)
    choose(env)
    assert 'tree_cut' not in e.step_note
    assert e.route_phase!='逐层下树'

@pytest.mark.parametrize('side,settled,hardstop,expected',[
    (.308,True,True,True), (.692,True,True,True), (.308,False,True,False),
    (.308,True,False,False), (.298,True,True,False), (.702,True,True,False)])
def test_stone_stop_only_with_full_footprint(side,settled,hardstop,expected):
    from mc_rl.day_safety import shelf_stop
    env,g,e,s=tree()
    s.update(x=side,z=.78,pitch=0.)
    g[k(0,-1,0)]=1
    g[k(0,-1,1)]=5
    g[k(0,0,2)]=5
    g[k(0,0,3)]=5
    if hardstop:g[k(0,1,2)]=5
    e.terrain=Terrain(s,g)
    assert shelf_stop(e.terrain,s,0,allow_step=True,settled=settled)==expected
