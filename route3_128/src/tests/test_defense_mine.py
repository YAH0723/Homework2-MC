"""Replay-derived scenarios on synthetic terrain. No seed-specific teacher code."""
from tests.test_defense import ready, mob
from tests.test_field import flat, choose, k
import pytest


def test_close_aim_at_timeout_and_during_escape():
    env,g=ready()
    env.state['hand']='wooden_sword'
    assert choose(env)=='attack'
    env.mem.ticks+=160
    env.priv['entities']=[mob(z=1.15)]
    env.priv['ray']['distance']=1.34
    assert choose(env)=='attack'
    env.expert.guard.escape_until=300
    env.mem.ticks+=16
    env.state['life']=6
    assert choose(env)=='attack'
    assert env.expert.guard.note['counter']
    env.priv['ray']['id']=96
    env.mem.ticks+=16
    assert choose(env)!='attack'


def test_cannot_repel_creeper_or_chase_past_timeout():
    env,g=ready(kind='Creeper')
    env.state['hand']='wooden_sword'
    assert choose(env)!='attack'
    env,g=ready()
    env.state['hand']='wooden_sword'
    choose(env)
    env.mem.ticks+=160
    env.priv.update(ray=None,entities=[mob(z=4)])
    assert choose(env)!='attack'
    assert env.expert.guard.note['mode']=='evade'


def test_shelter_needs_recent_damage_clearance():
    env,g=flat()
    choose(env)
    env.state.update(life=5)
    env.mem.ticks=8
    choose(env)
    guard=env.expert.guard
    for now in (16,104,120):
        env.mem.ticks=now
        assert choose(env) not in ('dig_down','seal_above')
        assert guard.note['mode']=='evade'
    env.mem.ticks=216
    assert choose(env) not in ('attack',)
    assert guard.note.get('mode')!='evade'


def test_turn_stall_escape():
    env,g=flat()
    e=env.expert
    choose(env)
    env.mem.ticks=8
    env.state['life']=8
    env.mem.last_macro='turn_right'
    e.still=e.looks=2
    assert choose(env)=='forward'
    assert e.guard.note['escape_stride']=='forward'


def test_stone_crosshair_before_distant_return():
    env,g=flat()
    e=env.expert
    e.field.outcrops.sites[(5.5,66.,4.5)]=(0,6)
    env.state.update(pitch=-15.)
    g[k(0,2,3)]=5
    env.priv['ray']=dict(type='stone',hit='block',distance=3.11)
    assert choose(env)=='equip_pickaxe'
    env.state['hand']='wooden_pickaxe'
    env.mem.ticks+=16
    assert choose(env)=='chop'
    assert e.route_phase=='零散试挖'
    env.mem.ticks+=32
    assert choose(env)!='chop'


@pytest.mark.parametrize('kind',[7,8,9])
def test_no_unsafe_stone_probe(kind):
    env,g=flat()
    env.expert.field.outcrops.sites[(5.5,66.,4.5)]=(0,6)
    g[k(0,1,2)]=5
    g[k(0,2,2)]=kind
    env.priv['ray']=dict(type='stone',hit='block',distance=1.51)
    assert choose(env) not in ('chop','equip_pickaxe')


def test_low_shelf_only_as_waypoint():
    env,g=flat()
    choose(env)
    e=env.expert
    e.field.outcrops.observe(e,env.state,{(x,61,z):5 for x in range(3) for z in (5,6)})
    assert len(e.field.outcrops.sites)==1
    assert next(iter(e.field.outcrops.sites))[1]==62
    assert not e.wall


def test_rock_loop_breaks_even_when_all_forward_strides_filtered(monkeypatch):
    env,g=flat()
    e=env.expert
    e.field.outcrops.sites[(.5,62,30.5)]=(0,6)
    monkeypatch.setattr(e,'goal_strides',lambda s,goal:[])
    moved=escaped=False
    for t in range(0,96,8):
        env.mem.ticks=t
        op=choose(env)
        moved|=op in ('forward','back','forward_jump')
        escaped|=bool(e.step_note.get('rock_escape'))
    assert moved and escaped


def test_recalled_coal_does_not_steal_second_half_of_a_probe():
    env,g=flat()
    e=env.expert
    e.field.seams[(4,65,13)]=(0,(.5,64.,4.5))
    env.state.update(hand='air')
    g[k(0,1,1)]=5
    env.priv['ray']=dict(type='stone',hit='block',distance=.51)
    assert choose(env)=='equip_pickaxe'
    env.mem.ticks+=16
    env.state['hand']='wooden_pickaxe'
    assert choose(env)=='chop'
    assert 'probe_before_recall' in e.step_note
    env.mem.ticks+=48
    assert choose(env)!='chop'


def test_recalled_coal_no_probe_in_liquid_or_after_ray_loss():
    env,g=flat()
    env.expert.field.seams[(4,65,13)]=(0,(.5,64.,4.5))
    g[k(0,1,1)]=5
    env.priv['ray']=dict(type='stone',hit='block',distance=.51)
    assert choose(env)=='equip_pickaxe'
    env.mem.ticks+=16
    env.state['hand']='wooden_pickaxe'
    g[k(1,1,1)]=7
    assert choose(env)!='chop'
    env.priv['ray']=None
    env.mem.ticks+=8
    assert choose(env)!='chop'


def test_adjacent_recalled_seams_share_stall_budget_and_accept_new_sighting():
    env,g=flat()
    e=env.expert
    for i in range(2):
        e.field.seams[(i,65,13)]=(0,(.5,64.,4.5))
    for i in range(9):
        env.mem.ticks=i*8
        e.field.returning=None
        choose(env)
    assert len(e.step_note['ore_reroute'])==2 and not e.field.seams
    env.mem.ticks+=8
    g[k(0,1,3)]=6
    env.priv['ray']=dict(type='coal_ore',hit='block',distance=2.51)
    assert choose(env)=='equip_pickaxe' and e.field.seams


@pytest.mark.parametrize('wet',[False,True])
def test_rejected_shaft_retains_step_cut_after_large_turn(wet):
    env,g=flat()
    e=env.expert
    env.state.update(x=.3,z=.3,yaw=60.,hand='air')
    env.mem.ticks=12500
    g[k(1,-1,0)]=1
    g[k(-1,0,0)]=g[k(-1,1,0)]=4
    if wet:g[k(-1,1,1)]=7
    e.cut_goal=(-1,64,0)
    e.cut_expiry=env.mem.decisions+14
    env.mem.last_macro='turn_left_big'
    env.priv['ray']=dict(type='dirt',hit='block',distance=.34642)
    op=choose(env)
    assert e.step_note.get('site_reject')
    if wet:
        assert op!='chop'
    else:
        assert op=='turn_right' and e.route_phase=='清障对准'
        env.state['yaw']=75.
        env.mem.ticks+=8
        env.priv['ray']['distance']=.31058
        assert choose(env)=='chop' and e.cut_cell==(-1,65,0)
