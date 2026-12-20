"""A prior rejected angle must not undo a locked jump every other action."""
from tests.test_recovery import ring, step
from mc_rl.privileged import grid_index

def test_decide_against_reversing_turns_after_water_alarm():
    env=ring()
    env.priv['grid'][grid_index(0,0,0)]=7
    e=env.expert
    e.grid=env.priv['grid']
    e.mem=env.mem
    e.swimming=True
    e.water_tries=20
    e.loop_event='连续 12 步未离开约两格范围'
    e.shore_exclude.append((-88,.5,.5,90))
    # Emulate a bank directly in front and a prior bad sector at its edge.
    for x in range(-8,9):
        for z in range(1,9):e.grid[grid_index(x,-1,z)]=4
    cmd=e.water_route(env.state,env.priv)
    assert cmd=='forward_jump'
    for _ in range(2):
        env.mem.last_macro=cmd
        env.mem.decisions+=1
        e.loop_event=''
        e.blocked+=1
        cmd=e.water_route(env.state,env.priv)
        assert cmd=='forward_jump'
    # No progress: drop the failed bearing, seek another shore segment.
    for _ in range(4):
        env.mem.last_macro=cmd
        env.mem.decisions+=1
        cmd=e.water_route(env.state,env.priv)
        if cmd.startswith('turn_'):break
    assert cmd.startswith('turn_')
    env.reset('eat',98)
    assert env.expert.bank_yaw is None and not env.expert.bank_failed

def test_locked_approach_cannot_be_reversed_by_old_rejection():
    env=ring()
    e=env.expert
    e.mem=env.mem
    e.grid=env.priv['grid']
    e.swimming=True
    e.shore_goal=(.5,2.5)
    e.shore_exclude.append((35,.5,.5,90))
    assert e.water_route(env.state,env.priv)=='forward_jump'


def test_stroke_cancel_on_landing():
    env=ring()
    env.priv['grid'][grid_index(0,0,0)]=7
    e=env.expert
    e.mem=env.mem
    e.grid=env.priv['grid']
    e.swimming=True
    e.water_tries=20
    e.loop_event='发生水中循环'
    command=e.water_route(env.state,env.priv)
    for _ in range(5):
        if command=='forward_jump':break
        env.state['yaw']+=dict(turn_left=-15,turn_right=15,turn_left_big=-60,turn_right_big=60)[command]
        command=e.water_route(env.state,env.priv)
    assert e.bank_yaw is not None and command=='forward_jump'
    env.priv['grid'][grid_index(0,0,0)]=1
    env.priv['grid'][grid_index(0,-1,0)]=4
    e.update_navigation(env.state,env.mem,env.priv)
    assert e.landing and not e.swimming and e.bank_yaw is None and not e.bank_failed
