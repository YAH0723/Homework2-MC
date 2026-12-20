"""V20 tree/terrain regressions on the 33-macro API, plus the two failed state patterns."""
import numpy as np
from mc_rl.privileged import GRID_CELLS, grid_index as k, _build_handlers, extract
from mc_rl.macros import MACROS
from mc_rl.navigation import LoopWatch
from tests.test_teacher_pilot import setup_route
from tests.test_independent import choose


def scene(task='wood'):
    env=setup_route(task)
    env.state.update(x=.5,y=64.,z=.5,pitch=0.,yaw=0.,air=300.)
    g=np.ones(GRID_CELLS,dtype=np.int8)
    for x in range(-10,11):
        for z in range(-10,11):g[k(x,-1,z)]=4
    env.priv=dict(grid=g,entities=[],ray=None)
    return env,g


def test_canopy_then_trunk_then_occlusion():
    env,g=scene()
    g[k(0,2,5)]=3
    assert choose(env)=='forward'
    assert env.expert.grove.lock==('leaves',0,66,5)
    g[k(1,1,5)]=2
    choose(env)
    assert env.expert.grove.lock==('log',1,65,5)
    env.state['yaw']=100.
    g[k(1,1,5)]=1
    choose(env)
    assert env.expert.grove.note['tree_source']=='memory'
    env.reset('wood',9890)
    assert env.expert.tree is None and env.expert.grove.lock is None


def test_ten_block_side_hint_turns_then_commits():
    env,g=scene()
    g[k(-8,1,4)]=2
    env.expert.lane=0.
    assert choose(env)=='turn_right_big'
    env.state['yaw']=60.
    assert choose(env)=='forward'
    assert env.expert.grove.lock==('log',-8,65,4)
    assert len(MACROS)==33


def test_new_block_ignores_other_chops_and_old_timeout():
    env,g=scene()
    env.expert.chip=6
    env.mem.decisions=23
    env.mem.ticks=504
    g[k(0,1,3)]=2
    env.priv['ray']=dict(type='log',hit='block',distance=2.5)
    assert choose(env)=='chop'
    assert env.expert.pending_log==(0,65,3)
    for _ in range(5):assert choose(env)=='chop'
    assert choose(env)!='chop'
    g[k(0,1,3)]=1
    g[k(0,1,2)]=2
    env.priv['ray']['distance']=1.5
    assert choose(env)=='chop'


def test_visible_drop_is_an_item_and_does_not_award_timber():
    env,g=scene()
    g[k(0,1,3)]=2
    env.priv['ray']=dict(type='log',hit='block',distance=2.5)
    assert choose(env)=='chop'
    env.mem.ticks+=48
    g[k(0,1,3)]=1
    _,entities,_=_build_handlers()
    e=entities().from_hero(dict(xpos=.5,ypos=64.,zpos=.5,priv_entities=[
        dict(name='item',quantity=1,type='log2',x=.5,y=64.,z=2.5)]))
    env.priv=extract(dict(priv_grid=g,priv_entities=e))
    assert env.priv['entities'][0]['name']=='log2'
    assert choose(env)=='forward' and env.expert.route_phase=='拾取原木'
    assert env.state['log']==0
    env.state['log']=1
    choose(env)
    assert env.expert.pickup is None


def test_dry_stair_aims_above_step_and_keeps_floor():
    env,g=scene('hunt')
    env.state.update(wooden_sword=1,hand='wooden_sword')
    for y in range(3):g[k(0,y,1)]=4
    env.priv['ray']=dict(type='dirt',hit='block',distance=.5)
    assert choose(env)=='chop'
    env.state['hand']='air'
    env.priv['ray']=None
    g[k(0,1,1)]=1
    for pitch in (0,-15,-30):
        env.state['pitch']=pitch
        assert choose(env)=='look_up'
    env.state['pitch']=-45
    env.priv['ray']=dict(type='dirt',hit='block',distance=.71)
    assert choose(env)=='chop'
    g[k(0,2,1)]=1
    env.priv['ray']=None
    assert choose(env)=='look_level'
    env.state['pitch']=0
    assert choose(env)=='forward_jump'
    assert g[k(0,0,1)]==4


def test_no_dig_through_water_or_lava():
    for code in (7,8):
        env,g=scene('hunt')
        env.state.update(wooden_sword=1,hand='air')
        g[k(0,0,1)]=g[k(0,1,1)]=4
        g[k(0,1,2)]=code
        env.priv['ray']=dict(type='dirt',hit='block',distance=.5)
        assert choose(env)!='chop'


def test_equipment_no_longer_erases_footprints():
    s=dict(x=0.,y=64.,z=0.,yaw=0.)
    w=LoopWatch()
    for m in ('forward','chop','equip_sword','look_up','equip_pickaxe'):
        w.update(s,m,False)
    assert len(w.steps)==1


def test_route_avoids_revisits_and_survives_short_escape():
    env,g=scene('hunt')
    env.state.update(wooden_sword=1,hand='air')
    e=env.expert
    for i in list(range(11))+list(range(9,-1,-1)):
        env.state['z']=i+.5
        env.mem.ticks+=8
        choose(env)
    assert e.exit_origin and len(e.trail)>=20
    assert e.exit_heading is not None
    env.reset('wood',9991)
    assert not e.trail and not e.failed_edges and e.exit_origin is None


def test_known_prey_takes_precedence_and_rearms():
    env,g=scene('hunt')
    env.state.update(wooden_sword=1,hand='air')
    assert choose(env)!='equip_sword'
    env.priv['entities']=[dict(dx=0.,dy=0.,dz=3.,name='Cow',id=6)]
    assert choose(env)=='equip_sword'
    assert env.expert.prey_id==6


def test_aim_trunk_before_clearing_side_leaves():
    env,g=scene()
    g[k(0,1,3)]=3
    g[k(-2,1,4)]=2
    env.priv['ray']=dict(hit='block',type='leaves',distance=2.5)
    assert choose(env)=='turn_right'
    assert env.expert.grove.lock==('log',-2,65,4)
