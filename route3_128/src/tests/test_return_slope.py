from tests.test_field import flat,choose,k
from tests.test_drift import portal
from mc_rl.mining import Drift
from mc_rl.woodcraft import wrap
import pytest

def test_high_bank_prefers_dry_descent_and_follows_up(monkeypatch):
    env,g=flat()
    e=env.expert
    env.state.update(x=-358.75,y=81.,z=269.69,yaw=-180.,pitch=45.)
    site=(-358.5,74.,265.5)
    e.field.outcrops.sites[site]=(0,40)
    def strides(s,goal):
        off=wrap(-165-s['yaw'])
        yield 5,off,(-358.,80.,268.)
        yield 3,wrap(-180-s['yaw']),(-358.75,81.,268.)
    monkeypatch.setattr(e,'goal_strides',strides)
    assert choose(env)=='look_level'
    env.state['pitch']=0.
    env.mem.ticks=8
    assert choose(env)=='turn_right'
    env.state['yaw']=-165.
    env.mem.ticks=16
    assert choose(env)=='forward'
    assert e.step_note['rock_stride'][1]==80

def test_failed_shoulder_aim_does_not_retake_control():
    env=portal()
    e=env.expert
    choose(env)
    w=e.wall
    w.shoulder=(-434,65,370)
    env.state.update(yaw=150.)
    assert e._realign(env.state,'测试')=='turn_right'
    assert not w.shoulder and w.realigning
    env.state['yaw']=165.
    assert choose(env)=='turn_right'
    env.state['yaw']=180.
    assert choose(env)=='back'
    assert not w.realigning

def test_pick_loss_returns_along_drift_first():
    env,g=flat()
    env.state.update(wooden_pickaxe=0,hand='air',z=4.5)
    e=env.expert
    e.wall=Drift((.5,64,1.5),0,stage='drive',start=(.5,64,.5),entry_offset=-1)
    e.field.outcrops.sites[(.5,64,1.5)]=(0,6)
    assert choose(env)=='back'
    assert e.wall.stage=='return' and e.field.outcrops.sites
