"""Synthetic local geology around the recorded offset. No world access."""
import math
import pytest
from tests.test_recovery import ring,step
from mc_rl.mining import Drift,face
from mc_rl.privileged import grid_index

def portal(off=.33426,material=4):
    env=ring(4)
    env.state.update(x=-434.5+off,y=64.,z=371.3,yaw=-180.,pitch=0.,hand='wooden_pickaxe',
                     wooden_pickaxe=1,view_brightness=(71.,94.),cobblestone=2)
    g=env.priv['grid']
    side=1 if off>=0 else -1
    for y in (0,1):
        for z in (-1,-2):g[grid_index(side,y,z)]=material
        g[grid_index(0,y,-3)]=5
    env.expert.wall=Drift((-434.5,64,370.5),180)
    env.priv['ray']=dict(hit='block',type='stone',distance=2.3)
    return env

def ray(env):
    # First solid cell on the simulated crosshair, including floor hits.
    s=env.state
    a,b=map(math.radians,(s['yaw'],s['pitch']))
    for i in range(1,801):
        r=i/200
        k=tuple(math.floor(v)-math.floor(s[key]) for v,key in zip((
            s['x']-math.sin(a)*r*math.cos(b),s['y']+1.62-r*math.sin(b),
            s['z']+math.cos(a)*r*math.cos(b)),'xyz'))
        material=env.priv['grid'][grid_index(*k)]
        if material!=1:
            env.priv['ray']=dict(type={4:'dirt',5:'stone'}.get(material,'other'),hit='block',distance=r)
            return k
    env.priv['ray']=None

@pytest.mark.parametrize('bias',[.33426,-.33426,.18,-.421])
@pytest.mark.parametrize('material',[4,5])
def test_offset_mouth_opens_before_advancing(bias,material):
    env=portal(bias,material)
    s=env.state
    side=1 if bias>0 else -1
    cuts=[]
    for i in range(56):
        k=ray(env)
        move=step(env)
        if move=='forward':
            assert env.expert.step_note['wide_clear']
            break
        if move=='chop':
            assert s['hand']==('wooden_pickaxe' if material==5 else 'air')
            assert k[0]==side and k[1] in (0,1)
            cuts.append(k)
            env.priv['grid'][grid_index(*k)]=1
        if move=='equip_pickaxe':s['hand']='air' if s['hand']=='wooden_pickaxe' else 'wooden_pickaxe'
        if move=='look_level':s['pitch']=0.
        s['pitch']+=dict(look_down=15,look_up=-15).get(move,0)
        env.mem.ticks+=8
    assert move=='forward' and len(cuts)==4 and not env.expert.retired

@pytest.mark.parametrize('offset,material', [((1,-1,-1),1),((1,1,-1),7),((2,1,-1),8),((1,2,-1),9)])
def test_unsafe_expansion_never_forces_forward(offset,material):
    env=portal()
    env.priv['grid'][grid_index(*offset)]=material
    assert step(env) in ('back','sneak')
    assert env.expert.wall and not env.expert.retired

def test_centered_free_lane_and_blocked_recovery():
    env=portal(.05,1)
    assert step(env)=='forward'
    assert step(env)=='forward'
    assert step(env)=='back'
    assert env.expert.wall and env.expert.wall.retries==1
    assert not env.expert.retired

def test_other_portal_remains_available():
    env=portal()
    step(env)
    e=env.expert
    entry=e.wall.entry
    e._finish_mine(env.state,'入口不可达')
    assert entry in e.bad_entries and not e.retired
    choice=face(env.state,{(x,y,370):5 for x in (-435,-434,-436) for y in (64,65)},e.retired,e.bad_entries)
    assert choice and choice.entry!=entry
    env.reset('torch',778)
    assert not e.bad_entries

def test_dim_mouth_widens_even_with_good_alignment():
    env=portal(.02,5)
    env.state['view_brightness']=(41.,63.)
    assert step(env).startswith('turn_')
    assert env.expert.step_note['widen_target']==(-434,65,370)

def test_no_retry_back_over_edge():
    env=portal()
    g=env.priv['grid']
    g[grid_index(1,1,-1)]=7
    g[grid_index(0,-1,1)]=1
    assert step(env)=='sneak'
    assert not env.expert.retired
