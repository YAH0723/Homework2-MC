"""Regression cases from the frozen teacher's observation/action logs."""
import base64
import zlib
import numpy as np
import pytest
from tests.test_field import flat, choose
from tests.test_recovery import TURNS
from mc_rl.coal_access import Attempt
from mc_rl.macros import expand
from mc_rl.terrain import Terrain


def test_viewpoint_drift_while_looking_does_not_expire_ore():
    env,g=flat('torch')
    e,s=env.expert,env.state
    s.update(x=163.1,y=85.,z=309.35,pitch=0.,yaw=195.,stick=3)
    choose(env)
    q=(165,82,303)
    e.field.seams[q]=(8648,(162.74255,85.,310.77359))
    for i in range(9):
        env.mem.ticks=8656+i*8
        if i:s.update(x=163.18347,z=309.11212)
        m=e.field.recall(e,s,{})
        assert q in e.field.seams and m!='chop', (i,e.step_note)
        if m in TURNS:s['yaw']+=TURNS[m]
        if m=='look_down':s['pitch']+=15
        if m=='look_up':s['pitch']-=15
    # Finite patience even when the remembered face never reappears.
    for i in range(9,40):
        env.mem.ticks=8656+i*8
        if q not in e.field.seams:break
        e.field.recall(e,s,{})
    assert q not in e.field.seams


# Recorded collision grid before a rejected stride. Only tests read this fixture.
GRID='eJztl9EKwyAMABswAf//h9dWGMxcmLa4bnb3UjgsFQ+0pqSeRPItomZWqY1AmnMiOfuReQPly2BR9XIHpaK8J+vSWa0gnMRSqWa9xE/pwgWNZg63LK1SUQaUNSZZ205JnypPrDFFo7OE4XA1oxpyVAbh2NEsp5On6QqHEsO1vK5BTJrll8n1cHDSQO7/BGPCAaN2yrZwP0H951acl+SG0XzE9e6UE4W7nquPuLuFwyvbkWvcP9xneQB8REjo'


def near_pit():
    env,g=flat()
    g[:]=np.frombuffer(zlib.decompress(base64.b64decode(GRID)),dtype=np.int8)
    s=env.state
    s.update(x=198.30000001192093,y=63.,z=292.0401960077704,yaw=-120.,pitch=0.,hand='air',
             wooden_pickaxe=2,wooden_sword=1,stick=3,cobblestone=54)
    env.mem.ticks=8184
    e=env.expert
    q=(203,61,287)
    e.field.seams[q]=(8184,(s['x'],s['y'],s['z']))
    e.field.access.lock=q
    e.field.access.targets[q]=Attempt(8096,7.58,heading=-120.)
    return env


def test_recorded_ravine_never_selects_vetoed_stride():
    env=near_pit()
    e,s=env.expert,env.state
    for i in range(20):
        m=choose(env)
        assert not e.step_note.get('veto_risk'),(i,m,e.step_note)
        if m in ('forward','back','forward_jump'):break
        if m in TURNS:s['yaw']+=TURNS[m]
        env.mem.ticks+=8
    assert m in ('forward','back','forward_jump')


def test_adjacent_seams_do_not_restart_turn_budget(monkeypatch):
    env,g=flat()
    e=env.expert
    choose(env)
    e.terrain=Terrain(env.state,g)
    f=e.field
    def turn(e,s,p,q):
        return e.note('确认煤矿','test','turn_right')
    monkeypatch.setattr(f.access,'aim',turn)
    for i in range(22):
        env.mem.ticks+=8
        q=(i%3,64,6)
        f.places={q:6}
        f.seams[q]=(env.mem.ticks,(.5,64.,.5))
        op=f.closest_ore(e,env.state,{})
        if op in ('forward','back','forward_jump'):break
        env.mem.last_macro=op
        if op in TURNS:env.state['yaw']+=TURNS[op]
    assert op in ('forward','back','forward_jump')
    assert len(f.seams)==3


def in_shaft():
    env,g=flat()
    e,s=env.expert,env.state
    s.update(y=67.,coal=2,stick=3,sky=0.,sealed=1.,torch=0.,pitch=-70.,light=0.,view_brightness=(6.,10.))
    env.mem.ticks=12600
    e.shaft_anchor=(s['x'],69.,s['z'])
    e.field.committed=True
    return env


def test_mined_while_digging_craft_inside_and_light():
    env=in_shaft()
    s=env.state
    assert choose(env)=='craft_torch'
    s.update(coal=1,stick=2,torch=4)
    for _ in range(12):
        env.mem.ticks+=8
        m=choose(env)
        if m=='place_torch':break
        assert m in TURNS or m=='look_level'
        for action in expand(m,s,8):
            if 'camera' in action:
                s['pitch']+=8*action['camera'][0]
                s['yaw']+=8*action['camera'][1]
    assert m=='place_torch'
    s.update(torch=3,view_brightness=(90.,120.))
    for _ in range(13):
        env.mem.ticks+=8
        assert choose(env)=='sneak'
    assert env.expert.lamp.confirmed


@pytest.mark.parametrize('missing',['coal','stick',None])
def test_no_illegal_or_unbounded_crafting(missing):
    env=in_shaft()
    if missing:env.state[missing]=0
    ops=[]
    for _ in range(8):
        ops.append(choose(env))
        env.mem.ticks+=8
    assert ops.count('craft_torch')==(0 if missing else 2)
    assert ops[-1]=='sneak'


# Two ordinary dry exits where the old retreat logic retained a dangerous bearing.
EXITS=[([193.9757298003161, 78.0, 233.81579658001303, -30.0, 15.0], 1, 'eJztlkmOwyAQRUUNvv+ROzZTDR8bZdGtqFObxM8fiOqZmFJC8avcdac+0z7rdzbJE3KtODElVkBuAV3R+pbYkdKrQzJM2cf0Ks5IFTFFTO38E2akipgipvHa/KSNuu9kDKP0S9xddN/h9Qj4TEryoGWKqwODzSs5+zWg7WCbmIBNpDi2fy55siPC8+o4nM061sM2WYPr5sdubSdXabyN+Pb+rjhei+M0sDfHJsXBIFPHaNvCnpQEi2duw0oWd+aiuKo4wnfE/VUh23DvhiB8TMxAJ64Em16mEcdmN82kaeuY06qbSybFntl/2gkFsA8Qh9jD3t0bKCFpt2FjYW+SNTySbN9rZrGg2M5nO++MnIDie9LblA8R95uVxPWONVa1R3EFQMcEMQVMujinKm7YvNC3UlFBXYKtQxA1+VExBSYg9xX3UO3pzzdQ60A/qTXZHZ0EwKaD3cnLwJH8X+LgkXgH0joJK4nriv3xFtgsQJyByfsPTDkdpw=='), ([37.380236167764366, 76.0, 326.3513834245631, -135.0, 0.0], 2, 'eJztVNEOxCAIC/j//3y3OKBI3Zbtnm6SLNEGLLZMEWk9RLal9BVg0tTWDvW1xg5QAFuAmDGm7ZkF7OmHLLkhu8ThOdo/5ZnQHJCEHoNUlqkA6thGy73t1ELILaeAVDB6e1c9m5jEOzUOwAqNWbeMyy2G0ATU5udtn9JMPHYOWmkQqtnqRFHepxLK1cBybAWtlAl2JViZdTiS3SLoxQzjLIUVbWoEdL3NuGkmXqUOrW/AjniUGiqAtfjkzEeRXMvXVYUrQSWlHj3w7TlLfU+qHd9BCOOiMOucz6yP1NDCrEmK01Gkv8arY5xj+4+0uDHR+Sl7xX4+8P8aS70VK1aseGd8AHR6E40=')]


@pytest.mark.parametrize("pose,level,packed",EXITS,ids=["shelf","pit"])
def test_retreat_rechecks_unsafe_bearing_after_turn(pose,level,packed):
    from mc_rl.day_safety import safe_motion
    env,g=flat()
    s,e=env.state,env.expert
    choose(env)
    g[:]=np.frombuffer(zlib.decompress(base64.b64decode(packed)),dtype=np.int8)
    s.update(zip(("x","y","z","yaw","pitch"),pose))
    e.grid=g
    e.terrain=Terrain(s,g)
    e.recovery_level=level
    e.recovery_anchor=(s['x'],s['z'])
    e.cross_yaw=s['yaw']
    e.cross_water=False
    e.aim_log=None
    e.blocked=0
    for i in range(9):
        e.step_note={}
        m=e._break_isolation(s)
        out=safe_motion(e,s,m)
        assert not e.step_note.get('veto_risk'),(m,e.step_note)
        if out in ('forward','forward_jump','back'):break
        if out in TURNS:s['yaw']+=TURNS[out]
        env.mem.last_macro=out
        env.mem.ticks+=8
    assert out in ('forward','forward_jump','back')
