"""Regression tests using synthetic terrain. No fixed map or world positions."""
import pytest
from tests.test_port20 import scene,k,choose
from mc_rl.terrain import Terrain
from mc_rl.site_choice import footprint
from mc_rl.branches import Branches

@pytest.mark.parametrize('task',['shelter','nightfall','survive_day'])
def test_stop_before_first_dig(task):
    env,g=scene(task)
    e=env.expert
    # A safe shaft needs a solid subfloor, not just a one-block platform.
    for x in range(-1,2):
        for z in range(-1,2):
            for h in (-2,-3):g[k(x,h,z)]=4
    env.mem.ticks=12000
    env.mem.last_macro='forward_jump'
    env.state.update(y=64.42)
    assert choose(env)=='sneak' and e.shaft_anchor is None
    env.state.update(y=64.,z=.9)
    assert choose(env)=='sneak' and e.shaft_anchor is None
    assert choose(env)=='dig_down' and e.shaft_anchor==(.5,64.,.9)

def test_empty_rim_does_not_start_a_shaft():
    env,g=scene('shelter')
    g[k(0,-1,0)]=1
    env.expert.ground_search=40
    for _ in range(4):
        assert choose(env)!='dig_down'
        assert env.expert.shaft_anchor is None

def setup_table(task='craft'):
    env,g=scene(task)
    env.state.update(planks=6,stick=4,crafting_table=1,z=.7)
    env.tracker.collected['log']=3
    return env,g

def test_bench_uses_support_and_avoids_failed_cell():
    env,g=setup_table()
    env.state['z']=.2
    assert choose(env)=='place_table'
    cell=footprint(env.state)
    assert choose(env).startswith('turn_')
    assert cell in env.expert.bench.failed and env.expert.bench.goal!=cell
    env.reset('craft',314159)
    assert not env.expert.bench.failed

@pytest.mark.parametrize('block,dy',[(7,-1),(1,-1),(5,0),(3,1)])
def test_bench_checks_obstructions(block,dy):
    env,g=setup_table()
    g[k(0,dy,2)]=block
    assert choose(env)!='place_table'
    assert env.expert.bench.goal!=footprint(env.state)

def test_return_path_at_actual_fork():
    env,g=scene('explore')
    # Dry T, west is our entry, east leads to a dead end. South is untried.
    for x in range(-10,11):
        for z in range(-10,11):
            if z!=0 and (x!=0 or z<0):
                g[k(x,0,z)]=g[k(x,1,z)]=5
    e=env.expert
    env.state.update(sky=0)
    e.step_note={}
    e.mem=env.mem
    e.grid=g
    e.terrain=Terrain(env.state,g)
    b=e.guard.exits.branches
    b.trail.append(((-4,64,0),0))
    b.observe(e,env.state)
    fork=(0,64,0)
    assert fork in b.nodes
    for x in range(1,7):
        env.state['x']=x+.5
        b.trail.append(((x,64,0),x*8))
    e.exit_origin=(6.5,.5)
    env.mem.ticks=64
    e.terrain=Terrain(env.state,g)
    b.begin(e,env.state)
    assert b.fork==fork and b.next_goal(e,env.state)[0]<6
    env.state['x']=.5
    e.terrain=Terrain(env.state,g)
    goal=b.next_goal(e,env.state)
    assert b.outbound and goal[0]==0 and goal[2]>2
    env.state['z']=goal[2]+.5
    assert b.next_goal(e,env.state) is None and e.exit_origin is None
    assert e.step_note['branch_done']==fork

def test_water_and_large_drop_break_return_path():
    env,g=scene()
    choose(env)
    e=env.expert
    b=e.guard.exits.branches
    assert b.trail
    e.swimming=True
    b.observe(e,env.state)
    assert not b.trail and not b.route
    e.swimming=False
    b.trail.append(((0,68,0),0))
    b.observe(e,env.state)
    assert len(b.trail)==1

def test_keep_return_until_new_branch_or_hard_limit():
    env,g=scene('explore')
    choose(env)
    e=env.expert
    s=env.state
    e.exit_origin=(.5,-12.5)
    e.exit_until=480
    b=e.guard.exits.branches
    b.route=[(2,64,0)]
    b.outbound=True
    b.until=120
    env.mem.ticks=64
    e.visit.clear()
    e.update_dry(s,env.mem,False)
    assert e.exit_origin is not None
    env.mem.ticks=121
    e.update_dry(s,env.mem,False)
    assert e.exit_origin is None
    e.exit_origin=(.5,-12.5)
    b.until=530
    env.mem.ticks=481
    e.update_dry(s,env.mem,False)
    assert e.exit_origin is None


def test_bench_no_extra_wait_when_motionless_on_unsuitable_site():
    env,g=setup_table()
    g[k(0,-1,0)]=1
    assert choose(env)=='sneak'
    assert choose(env) not in ('sneak','place_table')

@pytest.mark.parametrize('floor,loss,action,reverse',[
    (4,5,'forward',True),(7,5,'forward',False),(1,5,'forward',False),
    (4,2,'forward',False),(4,5,'forward_jump',False)])
def test_immediate_backtrack_only_for_verified_dry_stride(floor,loss,action,reverse):
    env,g=scene('explore')
    choose(env)
    g[k(0,-1,-1)]=floor
    e=env.expert
    e.prev.update(z=-.8,life=20,y=64.)
    env.mem.last_macro=action
    env.state['life']=20-loss
    env.mem.ticks+=8
    move=choose(env)
    assert bool(e.guard.note.get('reverse_stride'))==reverse
    if reverse:assert move=='back'
