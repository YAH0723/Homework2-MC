"""Synthetic collision geometry, including poses observed on development maps."""
import pytest
from tests.test_field import flat, choose, k, animal
from tests.test_recovery import TURNS
from mc_rl.day_safety import stride_risk, roof_face
from mc_rl.terrain import Terrain
from mc_rl.teachers import TEACHERS
from mc_rl.privileged import encode_block


@pytest.mark.parametrize('task',list(TEACHERS))
def test_visible_lava_reverse_and_keep_heading(task):
    env,g=flat(task)
    g[k(0,0,3)]=8
    e=env.expert
    for _ in range(3):
        move=choose(env)
        assert move in ('turn_left_big','turn_right_big')
        env.state['yaw']+=TURNS[move]
        env.mem.ticks+=8
    assert abs(env.state['yaw'])==180
    assert choose(env) in ('forward','sprint_jump')
    assert e.route_phase=='远离岩浆'
    env.state['z']-=1.6
    env.mem.ticks+=8
    assert choose(env) in ('forward','sprint_jump')
    env.state['z']-=3.2
    g[k(0,0,3)]=1
    choose(env)
    assert e.lava.target is None
    e.lava.target=(1,1)
    env.reset(task,89219)
    assert e.lava.target is None


def test_grazing_flow_and_hidden_lava():
    env,g=flat('explore')
    env.state.update(x=.77)
    g[k(1,0,2)]=encode_block('minecraft:flowing_lava')
    assert stride_risk(Terrain(env.state,g),env.state,'forward')[0]=='lava'
    g[k(1,0,2)]=1
    g[k(0,-2,2)]=8
    assert not stride_risk(Terrain(env.state,g),env.state,'forward')
    choose(env)
    assert env.expert.lava.target is None
    g[k(0,-1,-1)]=8
    assert stride_risk(Terrain(env.state,g),env.state,'back')[0]=='lava'


def test_slope_side_lava_not_a_cliff_or_water_behind():
    env,g=flat('explore')
    env.state.update(x=88.77685,z=271.64674,y=68.,yaw=-15.)
    g[k(1,-1,2)]=8
    for x in (-1,0,1):
        g[k(x,-1,-1)]=7
    for _ in range(6):
        m=choose(env)
        if m not in TURNS:break
        env.state['yaw']+=TURNS[m]
        env.mem.ticks+=8
    assert m in ('forward','forward_jump')
    t=Terrain(env.state,g)
    assert not t.straight(env.state,env.state['yaw'],2.15,{})[1]
    assert not stride_risk(t,env.state,m)


def test_lost_sheep_check_elevation_and_keep_same_id():
    env,g=flat('hunt')
    env.priv['entities']=[animal(11,'Sheep',4)]
    choose(env)
    env.state.update(y=59.)
    env.mem.ticks+=8
    env.priv['entities']=[animal(56,'Sheep',2)]
    assert choose(env)=='look_up'
    assert env.expert.prey_id==11
    env.state['pitch']=-15
    env.priv['entities']=[]
    for _ in range(20):
        env.mem.ticks+=8
        choose(env)
    assert env.expert.prey_id==11
    env.state.update(y=64.,pitch=0.)
    env.priv.update(entities=[animal(11,'Sheep',2)],ray=dict(type='Sheep',hit='entity',id=11,distance=2.))
    assert choose(env)=='attack'


def test_hunt_uses_real_stair_not_flat_scan():
    env,g=flat('hunt')
    env.priv['entities']=[animal(27,'Cow',4)]
    choose(env)
    env.state.update(y=61.,pitch=-30.)
    env.mem.ticks+=8
    env.priv['entities']=[]
    for z in range(1,6):
        for h in range(min(3,(z+1)//2)):g[k(0,h,z)]=4
    assert choose(env)=='forward_jump'
    assert env.expert.step_note['plan_mode']=='hunt'
    assert env.expert.prey_id==27


def shaft():
    env,g=flat('shelter')
    env.state.update(x=67.47951,y=77.,z=223.51276,yaw=-121.90985,pitch=85.,
                     dirt=10,sky=0.,hand='wooden_pickaxe')
    env.expert.shaft_anchor=(67.48,80.,223.51)
    for a,b in ((1,0),(-1,0),(0,1),(0,-1)):
        for h in (0,1,2):g[k(a,h,b)]=5
    return env,g


def test_realign_shallow_wall_then_change_face_on_failure():
    env,g=shaft()
    e=env.expert
    s=env.state
    assert roof_face(s)[1]>3
    faces=set()
    for i in range(12):
        move=choose(env)
        if move=='seal_above':
            side,h=roof_face(s)
            assert 2<h<3 and side not in faces
            faces.add(side)
            s['yaw']+=90
            s['pitch']=-70.
            if len(faces)==2:break
        else:
            assert move in TURNS
            s['yaw']+=TURNS[move]
        env.mem.ticks+=8
    assert len(faces)==2
    s.update(sealed=1,dirt=9)
    assert choose(env)=='sneak' and e.route_phase=='庇护等待'


@pytest.mark.parametrize('floor',[1,7,8,0,4])
def test_no_second_shaft_and_check_all_layers_before_deepening(floor):
    env,g=shaft()
    e=env.expert
    e.roof_misses={(1,0),(-1,0),(0,1),(0,-1)}
    env.state['hand']='air'
    old=e.shaft_anchor
    g[k(0,-3,0)]=floor
    op=choose(env)
    assert e.shaft_anchor==old
    if floor==4:
        assert op=='dig_down' and e.roof_lowered
        assert choose(env)!='dig_down'
    else:
        assert op!='dig_down'


def test_retreat_clears_route_and_blocks_return_only_temporarily():
    env,g=flat('explore')
    e=env.expert
    g[k(0,0,3)]=8
    choose(env)
    now=env.mem.ticks
    hot=(env.state['x'],env.state['z'])
    assert e.lava.recent(hot,now) and not e.lava.recent(hot,now+481)
    assert not e.lava.recent((20,20),now)
    assert e.next_exit>=e.walked+10
    assert not e.guard.exits.branches.route and e.exit_origin is None
    env.reset('explore',89318)
    assert not e.lava.hot
