"""Deterministic teacher checks. No replay observations or fixed world seeds."""
from tests.test_port20 import scene,choose,k
from tests.test_hunt_lock import _Pilot,mob
from mc_rl.terrain import Terrain


def pilot():
    h=_Pilot()
    s=dict(x=0.,y=64.,z=0.,pitch=0.,yaw=0.,food=20,wooden_sword=1,
           hand='wooden_sword',meat=0)
    def step(*entities,ray=None):
        h.mem.decisions+=1
        a=h.forage(s,dict(entities=entities,ray=ray))
        h.mem.last_macro=a
        return a
    return h,step


def test_fresh_distance_after_strike_and_real_second_swing():
    h,step=pilot()
    ray=dict(type='Cow',distance=1.6,id=10)
    assert step(mob(1.55,10),ray=ray)=='attack'
    step(mob(4,10))
    for _ in range(14):
        step(mob(4,10),mob(2,8))
    step(mob(1.83,10))
    assert h._hunt_best==1.83
    for _ in range(4):
        step(mob(1.83,10))
    assert step(mob(1.83,10),ray=ray)=='attack'
    assert h.prey_id==10


def test_meat_visible_one_frame_before_disappearance():
    h,step=pilot()
    assert step(mob(2,10),ray=dict(type='Cow',distance=1.7,id=10))=='attack'
    step(mob(3,10),mob(1,15,'porkchop'),mob(2,14,'beef'))
    assert h.prey_id==10
    step(mob(1,11))
    assert h.prey_id==14 and h.prey[0]=='beef'
    assert '入包' not in h.hunt_event


def test_sighting_while_preparing_and_expiry():
    for age in (120,900):
        env,g=scene('hunt')
        env.priv['entities']=[mob(4,9)]
        choose(env)
        e=env.expert
        assert e._preparation[1][2]==9
        env.mem.ticks+=age
        env.state.update(wooden_sword=1,hand='wooden_sword')
        env.priv['entities']=[]
        choose(env)
        assert (e.prey_id==9)==(age<640)
        assert e.last_intent!='attack'


def test_reacquisition_before_progress_timeout():
    h,step=pilot()
    for _ in range(18):
        step(mob(2,1))
    assert step(mob(2,1),ray=dict(type='Cow',distance=1.5,id=1))=='attack'


def test_detour_remains_committed_while_prey_visible_and_not_in_crosshair():
    env,g=scene('hunt')
    env.state.update(wooden_sword=1,hand='wooden_sword')
    env.priv['entities']=[dict(mob(3,9),dx=-1.8)]
    e=env.expert
    e.escape_origin=(.5,.5)
    e.escape_yaw=0.
    e.escape_until=env.mem.decisions+8
    assert choose(env)=='forward'
    assert e.prey_id==9 and e.route_phase=='绕障'


def test_water_not_walkable_and_shot_beats_detour():
    env,g=scene('hunt')
    env.state.update(wooden_sword=1,hand='wooden_sword')
    env.priv['entities']=[mob(4,10)]
    e=env.expert
    g[k(0,-1,1)]=7
    assert choose(env).startswith('turn_')
    assert e.step_note.get('landing') and abs(e.escape_yaw)>=45
    env.priv.update(entities=[mob(2,10)],ray=dict(hit='entity',type='Cow',id=10,distance=1.4))
    assert choose(env)=='attack'


def test_quantized_trunk_face_and_grounded_alternative():
    env,g=scene()
    e=env.expert
    g[k(0,1,3)]=2
    goal=('log',0,65,3)
    assert e.trunk_pose(env.state,env.priv,goal,(.5,64,.5))==(0.,0.)
    g[k(0,1,1)]=3
    assert e.trunk_pose(env.state,env.priv,goal,(.5,64,.5)) is None
    e.mem=env.mem
    e.grid=g
    e.terrain=Terrain(env.state,g)
    assert e.wood_stance(env.state,env.priv,goal,(.5,65.5,3.5)).startswith('turn_')
    assert e.grove.note['stance'] and e.step_note['landing']


def test_lead_never_authorizes_an_attack():
    h,step=pilot()
    step(mob(4,9))
    assert step(dict(mob(4,9),dx=1.))=='forward'
    assert h._lead[0]>0
    assert step(dict(mob(2,9),dx=1.),ray=dict(type='Cow',distance=2.,id=8))!='attack'
