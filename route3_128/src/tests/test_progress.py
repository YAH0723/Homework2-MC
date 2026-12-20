"""P0 regression cases use geometry, never seed numbers or scripted action tapes."""
from mc_rl.approach import Approach
from tests.test_port20 import scene,choose,k
from tests.test_hunt_lock import mob


def window(a,s,key,move='forward'):
    for j in range(12):
        a.observe(s,s,key,move if j%4==0 else 'turn_right',8*j)


def test_approach_requires_failed_stride_and_no_real_gain():
    a=Approach()
    s=dict(x=.5,z=.5,log=0)
    key=('log',0,66,9)
    window(a,s,key,'look_up')
    assert not a.stalled(s,key,True)
    window(a,s,key)
    assert not a.stalled(s,key,False)
    assert a.stalled(s,key,True)
    assert not a.stalled(dict(s,z=1.),key,True)
    a.observe(s,s,key,'chop',112)
    assert not a.stalled(s,key,True)
    window(a,s,key)
    a.observe(dict(s,log=1),s,key,'forward',120)
    assert not a.stalled(s,key,True)


def test_crown_exclusion_is_local_and_temporary():
    a=Approach()
    s=dict(x=.5,z=.5)
    key=('log',0,65,8)
    other=('leaves',2,68,10)
    a.reject(s,key,100,'alarm')
    assert a.excludes(s,other)
    assert not a.excludes(s,('leaves',5,68,10))
    assert not a.excludes(dict(s,z=5.),key)
    assert not a.excludes(dict(s,z=12.),other)
    a.observe(s,s,key,'chop',200,cleared=True)
    assert not a.excludes(s,other) and not a.exit
    a.reject(s,key,240,'alarm')
    a.observe(s,s,key,'look_down',568)
    assert not a.excludes(s,key) and not a.exit


def test_exit_wins_over_remote_cue_but_not_contact():
    env,g=scene()
    e=env.expert
    key=('log',0,65,8)
    g[k(0,1,8)]=2
    choose(env)
    assert e.grove.lock==key
    window(e.approach,env.state,key)
    e.track.update=lambda *a:'alarm'
    choose(env)
    assert e.approach.note['trigger']=='approach_loop' and e.route_phase=='离开环路'
    g[k(-5,2,2)]=3
    choose(env)
    assert e.route_phase=='离开环路' and e.view_hint is None
    env.priv['ray']=dict(type='log',hit='block',distance=1.2)
    assert choose(env)=='chop' and e.approach.exit is None


def roof():
    env,g=scene('hunt')
    env.state.update(wooden_sword=1,hand='wooden_sword',pitch=15.)
    env.priv['entities']=[mob(4,17)]
    assert choose(env)=='forward'
    g[k(0,2,0)]=3
    g[k(0,0,1)]=4
    return env,g


def test_flank_before_looking_up_and_same_id():
    env,g=roof()
    e=env.expert
    assert choose(env).startswith('turn_')
    assert e.step_note['flank_ticks']<e.step_note['clear_ticks']==136
    assert e.prey_id==17 and e.low_roof is None
    env.state['yaw']=e.escape_yaw
    assert choose(env)=='forward'
    assert e.prey_id==17


def test_no_sweep_through_water_and_shot_outranks_digging():
    env,g=roof()
    for i in (-1,1):
        for j in range(-2,3):g[k(i,-1,j)]=7
    e=env.expert
    assert choose(env)=='look_up' and e.step_note['flanks']==0
    assert e.low_roof and e.prey_id==17
    env.priv.update(entities=[mob(2,17)],ray=dict(type='Cow',id=17,distance=1.6,hit='entity'))
    # Behind the lip the body is still occluded. A ray alone cannot grant a shot.
    assert choose(env)!='attack' and e.prey_id==17
    env.priv['entities'][0]['dy']=1.
    env.state['pitch']=0.
    assert choose(env)=='attack' and e.prey_id==17 and not e.low_roof


def test_old_coordinates_expire_before_identity():
    env,g=scene('hunt')
    env.state.update(wooden_sword=1,hand='wooden_sword')
    env.priv['entities']=[mob(5,12)]
    choose(env)
    env.mem.ticks+=136
    env.priv['entities']=[mob(2,11)]
    assert choose(env).startswith('turn_')
    assert env.expert.prey_id==12 and '过期' in env.expert.hunt_event
    env.priv.update(entities=[mob(2,12)],ray=dict(type='Cow',id=12,distance=1.6,hit='entity'))
    assert choose(env)=='attack' and env.expert.prey_id==12

