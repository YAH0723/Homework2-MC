"""Old 21314476 pose and measured rays; synthetic safe/unsafe local terrain."""
import pytest
from tests.test_field import flat,choose,k
from mc_rl.coal_access import supported
from mc_rl.woodcraft import face_cell

Q=(-171,72,243)
def old_pose():
    env,g=flat()
    env.state.update(x=-171.30000001192093,y=74.,z=242.82087676986376,pitch=45.,
                     yaw=315.,hand='air',wooden_pickaxe=2,stick=3)
    g[k(1,1,1)]=g[k(1,0,1)]=g[k(1,-1,1)]=4
    g[k(1,-2,1)]=6
    env.priv['ray']=dict(hit='block',type='dirt',distance=.599942505)
    # Previous sighting is legitimate even when the crosshair is blocked.
    env.expert.field.seams[Q]=(0,(-171.3,74.,242.82))
    env.expert.field.access.lock=Q
    return env,g

def test_old_pose_clear_then_step_then_pick():
    env,g=old_pose()
    e=env.expert
    for j,pitch,r in [(1,45,.599942505),(0,60,.84845853),(-1,75,1.677)]:
        env.priv['ray']=dict(hit='block',type='dirt',distance=r)
        env.state['pitch']=pitch
        assert choose(env)=='chop'
        assert e.step_note['coal_cut']==(-171,74+j,243)
        assert e.route_phase==('煤矿清障' if j==1 else '煤矿阶梯')
        g[k(1,j,1)]=1
        env.mem.ticks+=48
    env.priv['ray']=dict(hit='block',type='coal_ore',distance=2.713)
    assert face_cell(env.state,env.priv['ray'])==Q
    assert choose(env)=='equip_pickaxe'
    env.state['hand']='wooden_pickaxe'
    env.mem.ticks+=16
    assert choose(env)=='chop' and e.route_phase=='采煤'
    env.mem.ticks+=48
    env.priv['ray']=None
    env.state['coal']=1
    assert choose(env)=='craft_torch'
    assert not e.field.seams and not e.field.access.targets

@pytest.mark.parametrize('material',[7,8,12])
def test_no_breach(material):
    env,g=old_pose()
    g[k(2,1,1)]=material
    assert choose(env)!='chop'

def test_never_break_support_or_unstable_landing():
    env,g=old_pose()
    choose(env)
    assert not supported(env.expert,env.state,(-172,73,242))
    g[k(1,1,1)]=g[k(1,-1,1)]=1
    env.state['pitch']=60.
    env.priv['ray']['distance']=.84845853
    assert choose(env)!='chop'

def test_reacquisition_cannot_reset_progress():
    env,g=old_pose()
    f=env.expert.field
    g[k(2,1,1)]=8
    for n in range(41):
        f.returning=Q
        env.mem.ticks=n*8
        choose(env)
        if n<40:
            assert env.expert.step_note.get('coal_idle')==8*n
    assert env.expert.step_note['ore_timeout']==Q and Q in f.fail
    assert Q not in f.seams

def test_safe_side_move_after_levelling():
    env,g=old_pose()
    e=env.expert
    g[k(2,1,1)]=8
    env.state['pitch']=75.
    env.priv['ray']=None
    from tests.test_recovery import TURNS
    for i in range(10):
        op=choose(env)
        if op=='look_level':
            assert 'coal_stance' in e.step_note
            env.state['pitch']=15.
        elif op in TURNS:env.state['yaw']+=TURNS[op]
        elif op in ('forward','forward_jump'):break
        else:pytest.fail(op)
        env.mem.ticks+=8
    assert op in ('forward','forward_jump') and e.field.access.lock==Q

def test_wrong_action_not_credited_and_shelter_still_wins():
    env,g=old_pose()
    assert choose(env)=='chop'
    env.mem.last_macro='noop'
    env.mem.ticks=48
    choose(env)
    assert 'coal_cleared' not in env.expert.step_note
    env.mem.ticks=12000
    choose(env)
    assert env.expert.field.committed and 'coal_cut' not in env.expert.step_note
