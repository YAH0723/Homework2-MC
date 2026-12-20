import pytest
from tests.test_field import flat,choose,k
from mc_rl.terrain import Terrain
from mc_rl.mining import Drift
from mc_rl.day_safety import safe_motion,airborne
from mc_rl.coal_access import Attempt

def test_hidden_goal_keeps_camera_in_area_mode():
    env,g=flat()
    e=env.expert
    choose(env)
    s=env.state
    q=(5,61,-2)
    e.wall=Drift((.5,64,1.5),180,stage='area',start=(.5,64,.5))
    e.field.seams[q]=(0,(.5,64,.5))
    e.field.access.lock=q
    e.field.access.targets[q]=Attempt(0,6.87,heading=0.)
    e.field.places={}
    s['yaw']=330.
    assert e.prospect(s,{'ray':None}).startswith('turn_')
    assert e.route_phase=='煤矿换位' and e.step_note['ore_hold']==q
    s['yaw']=0.
    assert e.prospect(s,{'ray':None})=='forward'
    env.mem.ticks=321
    e.prospect(s,{'ray':None})
    assert e.step_note['ore_timeout']==q

@pytest.mark.parametrize('op,d',[('forward',1),('back',-1)])
def test_walk_drop_no_lava(op,d):
    env,g=flat()
    choose(env)
    e=env.expert
    for h in (-1,-2):g[k(0,h,d)]=1
    assert safe_motion(e,env.state,op)==op
    g[k(0,-3,d)]=1
    assert safe_motion(e,env.state,op).startswith('turn_')
    assert e.step_note['veto_risk'][0]=='drop'

def test_mid_fall_no_second_forward():
    env,g=flat()
    choose(env)
    e=env.expert
    e.at_start=dict(env.state,y=66.)
    env.mem.last_macro='forward'
    g[k(0,-1,0)]=1
    env.state['y']=64.3
    e.terrain=Terrain(env.state,g)
    assert airborne(e,env.state)
    env.mem.last_macro='sneak'
    assert airborne(e,env.state)
    g[k(0,-1,0)]=4
    assert not airborne(e,env.state)

def test_dark_drift_remembers_side_face_but_not_ore():
    env,g=flat()
    choose(env)
    e=env.expert
    e.wall=Drift((.5,64,1.5),0,start=(.5,64,.5),depth=13.785)
    e._finish_mine(env.state,'实际画面变黑，尚未见煤')
    assert (.5,64,12.5) in e.retired
    g[k(0,1,2)]=6
    env.state['hand']='wooden_pickaxe'
    assert e.prospect(env.state,{'ray':dict(hit='block',type='coal_ore',distance=1.5)})=='chop'

def test_distant_lower_seam_with_reachable_obstacle():
    env,g=flat()
    choose(env)
    e=env.expert
    s=env.state
    s.update(pitch=30.,hand='air')
    g[k(0,0,2)]=4
    q=(0,62,5)
    e.field.seams[q]=(0,(.5,64,.5))
    ray=dict(hit='block',type='dirt',distance=1.733)
    assert e.field.access.aim(e,s,{'ray':ray},q)=='chop'
    assert e.step_note['coal_cut']==(0,64,2)

def test_can_walk_off_supported_rim_to_dry_ground():
    env,g=flat()
    choose(env)
    e=env.expert
    env.state['z']=.24
    for h in (-1,-2,-3):g[k(0,h,0)]=1
    e.terrain=Terrain(env.state,g)
    assert e.terrain.rim
    assert safe_motion(e,env.state,'back')=='back'
