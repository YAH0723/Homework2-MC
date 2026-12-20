import numpy as np
from mc_rl.privileged import _build_handlers, extract, GRID_CELLS,grid_index
from mc_rl.navigation import LoopWatch
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv,make_base_factory

def test_teacher_id_is_stable_and_legacy_table_still_works():
    _,ent,ray=_build_handlers()
    table=ent()
    a={'x':0.,'y':64.,'z':2.,'name':'Cow','id':'one'}
    b=dict(a,id='two',z=3.)
    grid=np.ones(GRID_CELLS,dtype=np.int8)
    def step():
        info=dict(xpos=0.,ypos=64.,zpos=0.,priv_entities=[a,b],
                  LineOfSight=dict(hitType='entity',x=a['x'],y=64.,z=a['z'],type='Cow',distance=2.))
        return extract(dict(priv_grid=grid,priv_entities=table.from_hero(info),priv_ray=ray().from_hero(info)))
    token=step()['entities'][0]['id']
    b['z']=1.
    obs=step()
    assert obs['entities'][1]['id']==obs['ray']['id']==token!=obs['entities'][0]['id']
    assert 'id' not in extract(dict(priv_grid=grid,priv_entities=[[1,0,0,2,1]]))['entities'][0]

def test_motion_detector_rejects_legitimate_straight_travel_and_waiting():
    detector=LoopWatch()
    s=dict(x=0,y=64,z=0,yaw=0)
    for _ in range(200):
        s['z']+=.9
        assert not detector.update(s,'forward_jump',True)
    for m in ('chop','sneak','dig_down','eat'):
        assert not any(detector.update(s,m,False) for _ in range(25))
    assert any(detector.update(s,'forward_jump',True) for _ in range(15))

def test_inland_exit_keeps_going_away_from_water():
    env=TaskEnv(make_base_factory('mock'),expert=Expert(),pov_size=128)
    env.reset('explore',901)
    e=env.expert
    e.swimming=True
    e.water_tries=3
    e.water_memory.append((.5,-1.5))
    e.lane=180
    env.state.update(yaw=0.,pitch=0.,x=.5,y=64.,z=.5,air=300)
    for i in range(7):
        g=np.ones(GRID_CELLS,dtype=np.int8)
        for x in range(-8,9):
            for z in range(-8,9):
                g[grid_index(x,-1,z)]=7 if z+i<0 else 4
        a=e.act(env.state,dict(grid=g,ray=None,entities=[]),env.mem,env.tracker)
        assert a=='forward'
        if i<5:assert e.route_phase=='离岸'
        env.mem.last_macro=a
        env.mem.decisions+=1
        env.state['z']+=1.
    assert e.landing is None and e.lane==0
    env.reset('eat',902)
    assert not e.track.steps and e.escape_yaw is None and not e.water_memory

def test_spinning_on_water_ring_commits_to_dry_bank():
    env=TaskEnv(make_base_factory('mock'),expert=Expert(),pov_size=128)
    env.reset('eat',903)
    e=env.expert
    # A single block in water, with a broad dry strip 2-4 blocks away on +X.
    g=np.ones(GRID_CELLS,dtype=np.int8)
    for x in range(-8,9):
        for z in range(-8,9):
            g[grid_index(x,-1,z)]=4 if x>=2 or (x==0 and z==0) else 7
    env.state.update(yaw=0.,pitch=0.,x=.5,y=63.,z=.5,air=300,meat=1)
    e.looks=6
    e.escape_until=20
    e.escape_yaw=90
    env.mem.last_macro='turn_right_big'
    for i in range(6):
        m=e.act(env.state,dict(grid=g,ray=None,entities=[]),env.mem,env.tracker)
        if m=='forward_jump':
            assert abs((env.state['yaw']+90+180)%360-180)<=60
            assert e.shore_goal is not None
            break
        env.state['yaw']+={'turn_right_big':60,'turn_left_big':-60,'turn_left':-15,'turn_right':15}[m]
        env.mem.decisions+=1
        env.mem.last_macro=m
    else:raise AssertionError('all directions near water, no movement attempt')
