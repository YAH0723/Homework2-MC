"""Pose and ray regressions from 21314476. Synthetic grid, no live result implied."""
import math
import pytest
from tests.test_single_stone import scene,step,grid_index as k
from mc_rl.woodcraft import face_cell


@pytest.mark.parametrize('x,z,yaw,pitch,first,second',[
    (-77.796,298.127,-45,15,2.741992,4.093574),
    (-74.385,298.128,-60,30,2.015850,3.180210)])
def test_same_ray_reaches_new_stone(x,z,yaw,pitch,first,second):
    env=scene()
    s=env.state
    s.update(x=x,y=72.,z=z,yaw=yaw,pitch=pitch,hand='wooden_pickaxe')
    ray=env.priv['ray']
    g=env.priv['grid']
    def place(r):
        ray['distance']=r
        a,b,c=face_cell(s,ray)
        return k(a-math.floor(x),b-72,c-math.floor(z))
    one=place(first)
    g[one]=5
    assert step(env)=='chop'
    g[one]=1
    env.mem.ticks+=48
    two=place(second)
    g[two]=5
    assert one!=two and step(env)=='chop'
    e=env.expert
    assert e.route_phase=='连续挖石' and not e.stone_samples
    assert e.step_note['probe_removed']!=e.step_note['probe_cell']
    assert e.step_note['probe_run']==1


def test_multiple_breaks_then_coal_no_fixed_count():
    env=scene()
    env.state['hand']='wooden_pickaxe'
    g=env.priv['grid']
    for j in range(6):
        g[k(0,1,j+1)]=5
        env.priv['ray']['distance']=.5+j
        assert step(env)=='chop'
        if j:assert env.expert.step_note['probe_run']==j
        g[k(0,1,j+1)]=1
        env.mem.ticks+=48
    env.priv['ray'].update(type='coal_ore',distance=2)
    assert step(env)=='chop' and env.expert.route_phase=='采煤'
    env.reset('torch',78664)
    assert env.expert.probe_origin is None and not env.expert.stone_samples


def test_failure_cools_only_exact_cell():
    env=scene()
    env.state['hand']='wooden_pickaxe'
    g=env.priv['grid']
    g[k(0,1,2)]=5
    assert step(env)=='chop'
    env.mem.ticks+=48
    env.priv['ray']['distance']=.5
    g[k(0,1,1)]=5
    assert step(env)=='chop'
    assert list(env.expert.stone_samples)==[(0,65,2)]
    assert not env.expert.probe_origin


@pytest.mark.parametrize('problem',['floor','water','sand','dark','no_pick','deviation'])
def test_chain_protects_footing_and_observes_action(problem):
    env=scene()
    env.state['hand']='wooden_pickaxe'
    g=env.priv['grid']
    g[k(0,1,2)]=5
    assert step(env)=='chop'
    g[k(0,1,2)]=1
    env.mem.ticks+=48
    env.priv['ray']['distance']=2.5
    g[k(0,1,3)]=5
    if problem=='floor':
        env.state['pitch']=30
        env.priv['ray']['distance']=3.24
        g[k(0,1,3)]=1
        g[k(0,-1,3)]=5
    if problem=='water':g[k(1,1,3)]=7
    if problem=='sand':g[k(0,2,3)]=9
    if problem=='dark':env.state['view_brightness']=(10.,14.)
    if problem=='no_pick':env.state.update(hand='air',wooden_pickaxe=0)
    if problem=='deviation':
        env.mem.last_macro='noop'
        step(env)
        assert not env.expert.probe_origin
        return
    assert step(env)!='chop'


def test_new_surface_off_ray_converts_to_supported_drift():
    env=scene()
    env.state['hand']='wooden_pickaxe'
    g=env.priv['grid']
    g[k(0,1,2)]=5
    assert step(env)=='chop'
    g[k(0,1,2)]=1
    env.priv['ray']=None
    g[k(0,0,3)]=5
    env.mem.ticks+=48
    step(env)
    assert 'probe_drift' in env.expert.step_note
    assert env.expert.wall
