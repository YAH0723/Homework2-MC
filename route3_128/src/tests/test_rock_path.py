import math
import pytest
from tests.test_field import flat,choose,k
from mc_rl.rock_path import opening
from mc_rl.woodcraft import wrap

def scene(material=3,length=8):
    env,g=flat()
    site=(.5,64,8.5)
    env.expert.field.outcrops.sites[site]=(0,12)
    env.state.update(hand='air',view_brightness=(80.,100.))
    for x in range(-length,length+1):g[k(x,1,1)]=material
    name={2:'log',3:'leaves',4:'dirt',5:'stone'}.get(material,'other')
    env.priv['ray']=dict(type=name,hit='block',distance=.5)
    return env,g,site

@pytest.mark.parametrize('v',[2,3,4,5])
def test_far_goal_costed_cut_and_resume(v):
    env,g,site=scene(v)
    e=env.expert
    op=choose(env)
    assert e.step_note['rock_return']==site and e.step_note['rock_range']==8
    assert e.step_note['rock_cost']['dig']>=6
    if v==5:
        assert op=='equip_pickaxe'
        env.state['hand']='wooden_pickaxe'
        env.mem.ticks+=16
        op=choose(env)
    assert op=='chop' and e.step_note['rock_cut']==(0,65,1)
    env.mem.ticks+=48
    g[k(0,1,1)]=1
    env.priv['ray']=None
    assert choose(env)=='forward'
    assert not e.step_note.get('rock_escape')
    assert e.field.outcrops.target==site

def test_short_detour_beats_long_swing():
    env,g,site=scene(2,0)
    op=choose(env)
    note=env.expert.step_note
    assert op.startswith('turn') and note['rock_cost']['dig']==0
    assert (0,64,1) not in note['rock_path']

@pytest.mark.parametrize('v',[7,8,9,12])
def test_do_not_cut_under_falling_blocks_or_liquid(v):
    env,g,site=scene()
    g[k(0,2,1)]=v
    assert choose(env)!='chop'
    assert not opening(env.expert,env.state,(0,64,0),0,1)

def test_no_ray_no_chop_and_no_floor_mining():
    env,g,site=scene()
    env.priv['ray']=dict(type='leaves',hit='block',distance=1.6)
    assert choose(env)!='chop'
    assert (0,65,1) in env.expert.cut_bad

def test_old_pose_recovery_keeps_goal_and_does_not_turn_back():
    env,g=flat()
    s=env.state
    e=env.expert
    site=(-139.5,82,222.5)
    s.update(x=-134.7,y=83.,z=217.7,yaw=120.)
    o=e.field.outcrops
    o.sites[site]=(0,8)
    choose(env)
    env.mem.ticks=40
    turns=[]
    for i in range(6):
        op=choose(env)
        note=e.step_note
        assert note['rock_goal']==site and note['rock_escape']==1
        assert note['exit_to'][0]<-135 and note['exit_to'][2]>217
        assert note['plan_mode']=='rock'
        if op=='forward':break
        assert op.startswith('turn')
        turns.append(op)
        s['yaw']+=(-1 if 'left' in op else 1)*(60 if 'big' in op else 15)
        env.mem.ticks+=8
    assert op=='forward' and len(turns)<4
    assert abs(wrap(s['yaw']-45))<=45
