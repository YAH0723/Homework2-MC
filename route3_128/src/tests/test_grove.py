"""Replay-shaped regressions for shared teacher behaviours. No seed conditions."""
from tests.test_port20 import scene,choose,k
from tests.test_hunt_lock import _Pilot,mob
from mc_rl.macros import MACROS

def ray(name,distance=1.5):
    return dict(hit='block',type=name,distance=distance)


def test_front_leaf_opens_a_view_then_inventory_marks_the_area():
    env,g=scene()
    e=env.expert
    g[k(0,1,2)]=3
    env.priv['ray']=ray('leaves')
    assert choose(env)=='chop' and e.route_phase=='树冠开口'
    assert not e.grove.finished
    g[k(0,1,2)]=2
    env.priv['ray']=ray('log')
    assert choose(env)=='chop' and e.route_phase=='采木'
    env.state['log']=1
    g[k(0,1,2)]=1
    g[k(1,2,2)]=3
    env.priv['ray']=None
    choose(env)
    assert e.grove.checked((1,66,2)) and not e.grove.lock
    env.mem.ticks+=1500
    choose(env)
    assert e.grove.checked((-2,67,3)) and not e.grove.lock
    # An adjacent trunk must remain accessible even inside an old canopy.
    g[k(1,1,3)]=2
    choose(env)
    assert e.grove.lock==('log',1,65,3)
    env.reset('wood',3292)
    assert not e.grove.finished and not e.grove.probes


def test_close_leaves_share_both_budget_and_memory():
    env,g=scene()
    e=env.expert
    for i in (1,2,3,4):
        g[k(0,1,i)]=3
        env.priv['ray']=ray('leaves',i-.5)
        choose(env)
        g[k(0,1,i)]=1
    assert len(e.grove.probes)==1
    assert e.grove.finished
    assert e.grove.checked((0,65,4))
    assert e.grove.probes[0,1]['cuts']<=3


def test_side_leaf_is_not_a_trunk_and_unexecuted_chop_does_not_count():
    env,g=scene()
    g[k(0,1,2)]=2
    env.priv['ray']=ray('log')
    assert choose(env)=='chop'
    env.mem.last_macro='look_up'
    env.state['log']=1
    env.priv['ray']=None
    g[k(0,1,2)]=1
    choose(env)
    assert not env.expert.grove.finished


def test_commit_to_open_exit_even_after_four_turns():
    env,g=scene('hunt')
    env.state.update(hand='wooden_sword',wooden_sword=1)
    e=env.expert
    e.looks=4
    e.escape_until=10
    e.escape_yaw=0.
    e.escape_origin=(.5,.5)
    assert choose(env)=='forward'
    assert e.recovery_anchor is None
    assert e.route_phase=='绕障'


def test_successful_cut_adopts_new_heading_and_failed_or_replaced_move_does_not():
    for actual,dz,adopt in [('forward',.65,True),('forward',0.,False),('turn_left',.65,False)]:
        env,g=scene('hunt')
        env.state.update(hand='wooden_sword',wooden_sword=1)
        e=env.expert
        e.lane=30.
        e.open_lane=((.5,.5),0.,'forward')
        env.state['z']+=dz
        env.mem.last_macro=actual
        e.update_dry(env.state,env.mem,False)
        assert e.lane==(0 if adopt else 30)
        assert e.open_lane is None


def test_lost_prey_sweep_does_not_snap_back_to_old_coordinates():
    h=_Pilot()
    s=dict(x=0.,y=64.,z=0.,yaw=0.,pitch=0.,wooden_sword=1,hand='wooden_sword',food=20,meat=0)
    def call(*entities):
        h.mem.decisions+=1
        m=h.forage(s,dict(entities=entities))
        h.mem.last_macro=m
        return m
    call(mob(2.,11))
    s['z']=1.3
    for _ in range(3):
        assert call()=='turn_right_big'
        s['yaw']+=60
    call(mob(2.,11))
    assert h._hunt_scan is None and h.prey_id==11
    assert '重新捕获' in h.hunt_event
    assert len(MACROS)==33



def test_contact_log_blocks_path_to_drop():
    env,g=scene()
    e=env.expert
    g[k(0,1,1)]=2
    env.priv['ray']=ray('log',.5)
    e.pickup=(.5,64.,2.3)
    e.pickup_until=env.mem.ticks+64
    assert choose(env)=='chop'
    assert e.route_phase=='采木' and e.pending_log==(0,65,1)


def test_unseen_drop_does_not_reverse_a_detour_before_a_step():
    env,g=scene()
    e=env.expert
    e.escape_yaw=0.
    e.escape_until=env.mem.decisions+5
    e.escape_origin=(.5,.5)
    e.pickup=(-1.5,64.,1.5)
    e.pickup_until=env.mem.ticks+64
    assert choose(env)=='forward'
    assert e.route_phase=='绕障'


def test_leveling_to_approach_high_trunk_is_followed_by_one_checked_step():
    env,g=scene()
    e=env.expert
    g[k(0,3,2)]=2
    env.state['pitch']=-45.
    assert choose(env)=='look_level'
    env.state['pitch']=0.
    assert choose(env)=='forward'
    assert e.approach_once is None


def test_lost_prey_does_not_cancel_committed_escape_before_first_step():
    # Replay pattern 485-488. A sheep is 3.63 blocks away and we have
    # turned 60 degrees to flank an unsafe approach. The new lane is clear.
    env,g=scene('hunt')
    env.state.update(hand='wooden_sword',wooden_sword=1,yaw=15.)
    e=env.expert
    e._start_hunt(('Sheep',(.5+2.57,64.,.5+2.57),60),0)
    e.prey_until=8
    e.escape_origin=(.5,.5)
    e.escape_yaw=15.
    e.escape_until=env.mem.decisions+8
    env.mem.last_macro='turn_right_big'
    assert choose(env)=='forward'
    assert e.route_phase=='绕障' and e.prey_id==60 and e._hunt_lost==1
    env.state['z']+=1.
    assert choose(env).startswith('turn_')
    assert e.route_phase=='狩猎'


def test_hunt_escape_must_revalidate_hazards():
    env,g=scene('hunt')
    env.state.update(hand='wooden_sword',wooden_sword=1,yaw=0.)
    e=env.expert
    e._start_hunt(('Sheep',(3.,64.,3.),7),0)
    e.prey_until=8
    e.escape_origin=(.5,.5)
    e.escape_yaw=0.
    e.escape_until=env.mem.decisions+8
    g[k(0,0,1)]=8
    assert choose(env) not in ('forward','forward_jump','sprint_jump')
    assert e.prey_id==7
