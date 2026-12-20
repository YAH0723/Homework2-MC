"""Search and retreat regressions on synthetic geometry. No game seeds in the policy."""
import math
import pytest
from tests.test_port20 import scene, k, choose
from tests.test_single_stone import scene as stone_scene, step
from mc_rl.terrain import Terrain


def test_far_trunk_ignore_aim_sliver():
    env,g=scene()
    e,s=env.expert,env.state
    s.update(x=.121,y=64.,z=.266,yaw=210.,pitch=15.)
    g[k(3,-1,-5)]=2
    choose(env)
    e.grove.lock=None
    e.escape_yaw=None
    ray=dict(hit='block',type='leaves',distance=3.90)
    p=dict(ray=ray,logs=[(3.379,-.5,-4.766)],log_aim={(3,63,-5):(-139.69,24.18)})
    assert e.wood_route(s,p) in ('forward','forward_jump')
    assert e.grove.lock==('log',3,63,-5)


def test_close_log_alternating_leaf_and_air_does_not_repeat(monkeypatch):
    env,g=scene()
    e,s=env.expert,env.state
    choose(env)
    key=('log',0,65,3)
    e.grove.lock=key
    e.escape_yaw=None
    monkeypatch.setattr(e,'wood_stance',lambda *a:None)
    p=dict(logs=[(0,1.5,3)],log_aim={(0,65,3):(11,0)})
    # Interleaving a missed ray must not clear the pose history.
    for yaw in [0,15,0,15,0]:
        s.update(yaw=yaw,pitch=0)
        p['ray']=None if yaw else dict(hit='block',type='leaves',distance=2.5)
        env.mem.last_macro='turn_left' if not yaw else 'turn_right'
        op=e.wood_route(s,p)
        if op in ('forward','forward_jump','chop'):break
    assert op in ('forward','forward_jump','chop')
    env.reset('wood',9)
    assert not e.aim_history


def test_cover_clear_top_first_then_verify_rock():
    env=stone_scene()
    s,g=env.state,env.priv['grid']
    e=env.expert
    s.update(hand='wooden_pickaxe')
    for h in (1,2,3):g[k(0,h,2)]=5 if h==1 else 9
    assert step(env)=='look_up'
    assert e.step_note['cover_top']==(0,67,2)
    for h,pitch in [(3,-45.),(2,-15.)]:
        s.update(pitch=pitch)
        env.priv['ray']=dict(hit='block',type='sand',distance=1.5/math.cos(math.radians(pitch)))
        if h==3:
            assert step(env)=='equip_pickaxe'
            s.update(hand='air')
        assert step(env)=='chop'
        assert e.step_note['cover_top']==(0,64+h,2)
        g[k(0,h,2)]=1
        env.mem.ticks+=48
    env.priv['ray']=None
    assert step(env)=='look_down'
    s.update(pitch=0.)
    env.priv['ray']=dict(hit='block',type='stone',distance=1.5)
    assert step(env)=='equip_pickaxe'
    s.update(hand='wooden_pickaxe')
    assert step(env)=='chop'
    assert e.step_note['probe_cell']==(0,65,2)


@pytest.mark.parametrize('danger',[7,8,0,12])
def test_refuse_unstable_cover(danger):
    env=stone_scene()
    g=env.priv['grid']
    g[k(0,1,2)]=5
    g[k(0,2,2)]=9
    g[k(1,2,2)]=danger
    step(env)
    assert not env.expert.cover_target
    assert env.expert.step_note.get('cover_refused')==(0,65,2)


def test_no_mining_during_exit_even_without_fork():
    env=stone_scene()
    env.priv['grid'][k(0,1,2)]=5
    e=env.expert
    e.exit_origin=(.5,.5)
    e.exit_until=300
    assert not e.guard.exits.branches.route
    assert step(env) not in ('chop','equip_pickaxe')
    assert e.route_phase in ('沿出口撤离','离开环路')


def test_reject_back_and_forth_with_real_motion():
    env,g=scene('explore')
    e,s=env.expert,env.state
    choose(env)
    planner=e.guard.exits
    e.exit_origin=(.5,-4.5)
    e.exit_until=500
    b=planner.branches
    b.fork=(-4,64,2)
    b.route=[b.fork]
    b.until=500
    for i,(a,c) in enumerate([(2,1),(1,0),(0,1),(1,2),(2,1)]):
        env.mem.ticks+=8
        env.mem.last_macro='forward'
        planner.mode='loop'
        planner.pending=(.5,a+.5),((0,64,a),(0,64,c)),'forward'
        s['z']=c+.5
        e.terrain=Terrain(s,g)
        planner.feedback(e,s)
    assert ((0,64,2),(0,64,1)) in planner.fail
    assert 'return_cycle' in e.step_note
    assert not planner.path
    assert b.fork==(-4,64,2)


def test_dry_fork_beats_pacing_even_if_revisited():
    env,g=scene('explore')
    e,s=env.expert,env.state
    choose(env)
    planner=e.guard.exits
    e.exit_origin=(.5,-6.)
    for x in range(-6,0):planner.visits[(x,64,0)]=(4,300)
    planner.plan(e,s,'loop',None,(-5,64,0))
    assert planner.path[-1]==(-5,64,0)


def test_sand_shaft_in_flight_recheck_before_digging_again():
    from tests.test_sand_site import sandy
    env,g=sandy()
    s,e=env.state,env.expert
    assert choose(env)=='dig_down'
    s['y']=62.23
    for x,z in ((0,1),(0,-1),(1,0),(-1,0)):
        g[k(x,0,z)]=g[k(x,1,z)]=9
    g[k(0,-3,0)]=1
    env.mem.ticks+=48
    assert choose(env)=='sneak'
    assert 'shaft_settle' in e.step_note
    s['y']=62.
    env.mem.ticks+=8
    assert choose(env)=='seal_above'
    s.update(yaw=90.,pitch=-70.)
    env.mem.ticks+=32
    assert choose(env) not in ('dig_down','sneak')
    assert 'site_open' in e.step_note


def test_site_escape_opens_step_and_preserves_landing():
    from mc_rl.fieldwork import site_release
    env,g=scene('shelter')
    s,e=env.state,env.expert
    s.update(yaw=0.,pitch=0.,hand='air')
    g[k(0,0,1)]=g[k(0,1,1)]=4
    choose(env)
    e.aim_log=dict(type='dirt',hit='block',distance=.5)
    assert site_release(e,s)=='chop'
    assert e.step_note['site_open']==(0,65,1)
    g[k(0,1,1)]=1
    assert site_release(e,s)=='forward_jump'
    assert e.field.site_step is None
    g[k(0,1,1)]=4
    g[k(1,1,1)]=8
    assert site_release(e,s) is None


def test_site_release_only_crosses_to_visible_landing():
    from mc_rl.fieldwork import site_release
    env,g=scene('shelter')
    s,e=env.state,env.expert
    choose(env)
    for x in range(-8,9):
        g[k(x,-1,1)]=7
    assert site_release(e,s)=='forward_jump'
    assert 'site_bank' in e.step_note
    assert e.cross_goal==e.step_note['site_bank']
    for x in range(-8,9):
        for z in range(2,9):g[k(x,-1,z)]=7
    assert site_release(e,s) is None


# Actual pre-action grid from the second coast run. Relative geometry only.
SHELF='eJztlDkOwCAMBE3hYv//4RQICcHiBEjhEE858oG8EiktAjDXSWAkW4sCkVpLSEaVSGFShVUeIz1iphnBOcYIjsud4JqZKK6V3fZhZdbPtp8VHMMM7vannW93Lz+Nw3tGcMtMHoS1s5l80WD73pN+GlwQBMErXDqBHBQ='


def shelf_case():
    import base64,zlib,numpy as np
    from tests.test_field import flat
    env,g=flat('survive_day')
    g[:]=np.frombuffer(zlib.decompress(base64.b64decode(SHELF)),dtype=np.int8)
    s=env.state
    s.update(x=.70233159415676,y=67.,z=.45587138592788,yaw=-30.,pitch=15.,
             hand='air',wooden_sword=1,wooden_pickaxe=2,dirt=1,stick=3,meat=2)
    env.mem.ticks=9432
    e=env.expert
    e.still=10
    return env,g


def test_actual_sand_rim_selects_cardinal_walk_after_recheck():
    from mc_rl.day_safety import _dry_exit
    env,g=shelf_case()
    s,e=env.state,env.expert
    t=Terrain(s,g)
    assert not any(_dry_exit(t,s,d) for d in range(-165,181,15))
    assert choose(env)=='turn_left_big'
    s['yaw']-=60
    env.mem.ticks+=8
    assert choose(env)=='forward'
    assert e.step_note['rim_shelf']


@pytest.mark.parametrize('offset,value',[
    ((1,-1,0),1),((1,0,0),7),((2,0,0),1),((2,1,0),1),
    ((2,1,0),8),((1,1,0),12),((2,0,0),0)])
def test_no_wall_stop_after_changed_surface(offset,value):
    from mc_rl.day_safety import shelf_stop
    env,g=shelf_case()
    s=env.state
    assert shelf_stop(Terrain(s,g),s,-60)
    assert not shelf_stop(Terrain(s,g),s,-45)
    g[k(*offset)]=value
    assert not shelf_stop(Terrain(s,g),s,-60)
