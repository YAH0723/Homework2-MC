"""Spatial scouting should never substitute a new objective for a known one."""
import math
import pytest

from tests.test_teacher_priorities import flat, step, cow, k
from mc_rl.region_memory import zone, RegionMemory
from mc_rl.dry_travel import project


def point(x,z,y=64):
    return dict(x=x+.5,z=z+.5,y=y)


def returning(task='explore'):
    env,g=flat(task)
    f=env.expert.field
    for i,(x,z) in enumerate([(4,4),(4,12),(12,12),(12,4)]):
        f.regions.observe(point(x,z),i)
    env.state.update(point(4,4))
    env.mem.decisions=4
    return env,g


@pytest.mark.parametrize('task',['explore','wood','hunt','eat','torch','survive_day'])
def test_return_to_large_square_steers_then_moves_to_new_sector(task):
    env,g=returning(task)
    f=env.expert.field
    op=step(env)
    assert op.startswith('turn_') and env.expert.step_note['region_loop']==4
    yaw=f.regions.exit_yaw
    previous=set(f.visited)
    assert zone(project(env.state,yaw,8.)) not in previous
    for _ in range(10):
        if op.startswith('turn_'):
            env.state['yaw'] += (-1 if 'left' in op else 1)*(60 if 'big' in op else 15)
        else:
            assert op=='forward'
            env.state['x'],env.state['z']=project(env.state,0,1.7)
        op=step(env)
        # The first newly entered sector may be nearer than the 8-block
        # projection when crossing a corner diagonally.
        current=zone((env.state['x'],env.state['z']))
        if current not in previous:break
        assert f.regions.exit_yaw==yaw
    assert current not in previous and current in f.visited
    assert f.regions.exit_yaw is None


def test_boundary_jitter_and_small_turnaround_are_not_large_loops():
    m=RegionMemory()
    for i in range(100):
        m.observe(point(7+i%2,7+(i//2)%2),i)
    assert not m.loop_size and len(m.entries)==1
    for i,z in enumerate([4,12,20,12,4]):
        m.observe(point(4,z),i+100)
    assert not m.loop_size


def test_out_and_back_and_negative_cells():
    m=RegionMemory()
    for i,x in enumerate([-4,-12,-20,-28,-20,-12,-4]):
        m.observe(point(x,4),i)
    assert m.loop_size==4 and m.visited[-1,0]==2
    for i in range(30):
        m.observe(point(-4,4),i+7)
    assert not m.loop_size and m.visited[-1,0]==2


def test_known_targets_beat_scouting():
    env,g=returning('survive_day')
    cow(env)
    assert step(env)=='attack' and env.expert.prey_id==11
    assert 'region_exit_yaw' not in env.expert.step_note
    env,g=returning('wood')
    g[k(0,1,2)]=2
    env.priv['ray']=dict(hit='block',type='log',distance=1.7)
    assert step(env)=='chop'
    env,g=returning('torch')
    g[k(0,1,2)]=6
    env.priv['ray']=dict(hit='block',type='coal_ore',distance=1.7)
    assert step(env)=='equip_pickaxe'


def test_no_new_safe_exit_does_not_force_a_turn_or_water_crossing():
    env,g=returning()
    # North/south corridor, but the only safe exit is the visited forward area.
    for x in range(-6,7):
        for z in range(-6,7):
            if x!=0 or z<0:
                g[k(x,-1,z)]=7
    op=step(env)
    assert env.expert.step_note.get('region_fallback')=='no_clear_new_exit'
    assert env.expert.field.regions.exit_yaw is None
    assert op=='forward'


def test_cancel_exit_when_ground_changes_and_reset_with_episode():
    env,g=returning()
    assert step(env).startswith('turn_')
    m=env.expert.field.regions
    env.state['yaw']=m.exit_yaw
    for d in (1.,1.6,2.3,3.):
        x,z=project(env.state,0,d)
        g[k(math.floor(x)-4,-1,math.floor(z)-4)]=8
    assert step(env) not in ('forward','forward_jump','sprint_jump')
    env.reset('explore',920001)
    assert not env.expert.field.visited
    assert env.expert.field.regions.exit_yaw is None
