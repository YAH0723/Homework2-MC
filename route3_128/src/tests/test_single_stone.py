"""A lone stone merits one trial. Coal and active tunnels have priority."""
from tests.test_recovery import ring, step
from mc_rl.privileged import grid_index


def scene():
    env = ring(4)
    env.state.update(wooden_pickaxe=1, hand='air', view_brightness=(65.,86.))
    env.priv['ray'] = dict(hit='block', type='stone', distance=1.5)
    return env


def test_isolated_stone_before_detour_no_loop_and_reset():
    env = scene()
    env.priv['grid'][grid_index(0,1,2)] = 5
    assert step(env) == 'equip_pickaxe'
    env.state['hand'] = 'wooden_pickaxe'
    assert step(env) == 'chop'
    assert env.expert.route_phase == '零散试挖'
    assert step(env) == 'equip_pickaxe' and len(env.expert.stone_samples)==1
    env.state['hand']='air'
    assert step(env) not in ('equip_pickaxe','chop')
    env.reset('torch',777)
    assert not env.expert.stone_samples and not env.expert.pending_sample


def test_do_not_count_student_deviation_and_recheck_after_switch():
    env=scene()
    assert step(env)=='equip_pickaxe'
    env.state['hand']='wooden_pickaxe'
    assert step(env)=='chop'
    env.mem.last_macro='noop'
    assert step(env)=='chop' and not env.expert.stone_samples
    env.priv['ray']['type']='coal_ore'
    assert step(env)=='chop' and env.expert.route_phase=='采煤'
    env.priv['ray']['type']='leaves'
    assert step(env)=='equip_pickaxe' and env.expert.route_phase=='收镐'


def test_floor_and_steep_hits_are_rejected():
    env=scene()
    env.state['pitch']=30
    env.priv['ray']['distance']=3.24
    assert step(env) not in ('equip_pickaxe','chop')
    env.state['pitch']=80
    env.priv['ray']['distance']=1.0
    assert step(env) not in ('equip_pickaxe','chop')


def test_visible_but_off_axis_aim_before_swing():
    env=scene()
    env.priv['grid'][grid_index(1,1,3)]=5
    env.priv['ray']=None
    assert step(env)=='turn_left'
    assert env.expert.route_phase=='对准裸石'
    env.priv['ray']=dict(hit='block',type='dirt',distance=1.)
    assert step(env) not in ('equip_pickaxe','chop')


def test_visible_stone_far_and_gap():
    env=scene()
    env.priv['grid'][grid_index(0,1,5)]=5
    env.priv['ray']=None
    assert step(env)=='forward' and env.expert.route_phase=='靠近裸石'
    env.priv['grid'][grid_index(0,0,1)]=7
    step(env)
    assert env.expert.route_phase!='靠近裸石'
