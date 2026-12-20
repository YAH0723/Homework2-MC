"""Recorded poses with synthetic local grids. No real-world success inferred."""
from tests.test_field import flat, choose, k
from mc_rl.day_safety import jump_risk
from mc_rl.terrain import Terrain
from mc_rl.macros import expand

def test_reject_counter_and_loop_have_priority():
    env,g=flat()
    e=env.expert
    env.expert.shelter_tick=11500  # replay the earlier schedule
    env.mem.ticks=11208
    for x in range(-9,10):
        for z in range(-9,10):
            if z<4:g[k(x,-3,z)]=1
    e.field.rejections=8
    for i in range(3):
        op=choose(env)
        assert e.route_phase=='选址脱困'
        assert e.step_note['plan_mode']=='site'
        assert e.step_note['exit_to'][2]>=5
        assert op in ('forward','turn_left','turn_right','turn_left_big','turn_right_big')
        env.mem.ticks+=8
    # Local ground becomes safe. Stop and verify even while exiting.
    for x,z in ((0,0),(0,1),(1,0),(-1,0),(0,-1)):g[k(x,-3,z)]=4
    assert choose(env) in ('sneak','dig_down')

def test_alarm_before_ordinary_transit():
    env,g=flat()
    g[k(0,-3,0)]=1
    env.expert.shelter_tick=11500  # replay the earlier schedule
    env.mem.ticks=11208
    e=env.expert
    choose(env)
    e.loop_event='重复位置'
    from mc_rl.fieldwork import site_search
    site_search(e,env.state,'此处不宜开挖')
    assert e.step_note['site_escape_begin']=='重复位置'
    assert e.route_phase=='选址脱困'

def test_airborne_incident_and_recovery():
    env,g=flat()
    env.mem.last_macro='forward_jump'
    env.state.update(x=-89.09,y=67.0244240882,z=361.05,yaw=135.)
    assert choose(env)=='sneak'
    assert env.expert.route_phase=='落地保护'
    env.state['y']=67.
    choose(env)
    assert env.expert.route_phase!='落地保护'

def test_lava_at_end_of_jump_and_under_floor():
    env,g=flat()
    s=env.state
    g[k(0,-2,3)]=8
    assert not jump_risk(Terrain(s,g),s,3.15)
    g[k(0,-1,3)]=1
    assert jump_risk(Terrain(s,g),s,3.15)[0]=='lava'
    g[k(0,-2,3)]=g[k(0,-3,3)]=1
    assert jump_risk(Terrain(s,g),s,3.15)[0]=='drop'
    g[k(0,-1,3)]=4
    assert not jump_risk(Terrain(s,g),s,3.15)

def test_torch_realign_repickup_and_verify():
    env,g=flat('shelter')
    e=env.expert
    s=env.state
    s.update(x=375.30,y=57.,z=252.40,yaw=90.,pitch=-70.,torch=4,sealed=1,sky=0.,light=0.,view_brightness=(6.85,10.))
    e.shaft_anchor=(s['x'],61.,s['z'])
    def step():
        m=choose(env)
        for a in expand(m,s,8):
            if 'camera' in a:
                s['pitch']+=8*a['camera'][0]
                s['yaw']+=8*a['camera'][1]
            env.mem.ticks+=8
        return m
    assert step()=='look_level'
    for attempt in range(2):
        for _ in range(12):
            op=step()
            if op=='place_torch':break
            assert op.startswith('turn_')
        assert op=='place_torch' and s['pitch']==60
        assert e.step_note['torch_gap']>=.5
        s['torch']=3
        env.tracker.events['torch_placed']=1
        assert step()=='sneak'
        if not attempt:
            s['torch']=4
            assert step()=='sneak'
        else:
            s['view_brightness']=(88.,100.)
            for _ in range(11):assert step()=='sneak'
            assert e.lamp.confirmed and len(e.lamp.failed)==1

def test_landing_diagnostic_has_plan_after_workshop(monkeypatch):
    env,g=flat()
    e=env.expert
    choose(env)
    e.landing=(.5,.5)
    e.field.outcrops.sites[(5,64,5)]={}
    e.teacher.plan=''
    monkeypatch.setattr(e,'relocate',lambda *args:'forward')
    assert e.teacher.choose(env.state,env.priv,env.tracker)=='forward'
    assert e.teacher.plan.startswith('上岸')
