import numpy as np
from tests.test_recovery import ring,step
from mc_rl.macros import MACROS,MACRO_INDEX,action_mask,expand
from mc_rl.privileged import grid_index
from mc_rl.mining import face,dark

def wall():
    env=ring(4)
    env.state.update(wooden_pickaxe=1,hand='air',light=0,view_brightness=(62.,105.))
    for x in range(-2,3):
        for y in range(3):
            env.priv['grid'][grid_index(x,y,2)]=5
    env.priv['ray']=dict(type='stone',distance=1.5,hit='block')
    return env

def test_air_slot_and_unchanged_index():
    s=wall().state
    assert len(MACROS)==33 and MACRO_INDEX['equip_pickaxe']==23
    assert expand('equip_pickaxe',s,8)[0]=={'equip':'wooden_pickaxe'}
    s['hand']='wooden_pickaxe'
    assert action_mask(s)[23] and expand('equip_pickaxe',s,8)[0]=={'equip':'air'}
    assert expand('chop',s,8)[0]=={'attack':1}
    for item in ('wooden_sword','other','beef'):
        s['hand']=item
        assert expand('chop',s,8)[:3]==[{'equip':'air'},{},{'attack':1}]

def test_connected_vertical_face_only():
    s=wall().state
    assert not face(s,{(i,64,2):5 for i in range(9)},[])
    assert not face(s,{(i,y,2):5 for i in (-2,2) for y in (64,65)},[])
    grid={(x,y,2):5 for x in range(-2,3) for y in (64,65)}
    a=face(s,grid,[])
    assert a.entry==(.5,64,2.5) and a.yaw==0 and not face(s,grid,[a.entry])

def test_equips_then_checks_ray_again():
    env=wall()
    assert step(env)=='equip_pickaxe'
    env.state['hand']='wooden_pickaxe'
    env.priv['ray']['type']='dirt'
    assert step(env)=='equip_pickaxe'
    assert env.expert.route_phase=='收镐'
    env.state['hand']='air'
    assert step(env)=='chop'

def test_cut_upper_lower_then_advance_beyond_seven():
    env=wall()
    env.state['hand']='wooden_pickaxe'
    g=env.priv['grid']
    for n in range(4):
        env.state.update(z=.5+n,pitch=0.)
        env.priv['ray']['distance']=1.5
        g[grid_index(0,1,2)]=g[grid_index(0,0,2)]=5
        assert step(env)=='chop'
        assert env.expert.wall.yaw==0
        g[grid_index(0,1,2)]=1
        assert step(env)=='look_down'
        env.state['pitch']=30
        env.priv['ray']['distance']=1.73
        assert step(env)=='chop'
        g[grid_index(0,0,2)]=1
        g[grid_index(0,0,3)]=g[grid_index(0,1,3)]=5
        assert step(env)=='look_level'
        env.state['pitch']=0
        assert step(env)=='forward'
    env.state.update(z=4.5,view_brightness=(8.,12.))
    assert step(env)=='back'
    assert env.expert.wall.stage=='return'
    env.state['z']=.5
    assert step(env)=='equip_pickaxe' and env.expert.wall is None
    assert len(env.expert.retired)==1
    env.reset('torch',300003)
    assert not env.expert.retired

def test_light_reading_alone_not_dark_and_coal_priority():
    env=wall()
    assert not dark(env.state)
    env.state.update(view_brightness=(8,12), hand='wooden_pickaxe')
    assert dark(env.state)
    env.priv['ray']['type']='coal_ore'
    assert step(env)=='chop' and env.expert.route_phase=='采煤'

def test_do_not_cut_floor_or_move_over_pit():
    env=wall()
    env.state['hand']='wooden_pickaxe'
    assert step(env)=='chop'
    env.priv['grid'][grid_index(0,1,2)]=1
    env.state['pitch']=30
    env.priv['ray']['distance']=3.24
    assert step(env)!='chop'
    env.priv['grid'][grid_index(0,-1,1)]=1
    assert step(env) not in ('chop','forward','forward_jump')
