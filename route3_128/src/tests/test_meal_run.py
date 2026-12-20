"""Exercise the eat task with real macros and synthetic terrain only."""
import numpy as np
import pytest

from mc_rl.expert import Expert
from mc_rl.privileged import GRID_CELLS, grid_index
from mc_rl.task_env import TaskEnv, make_base_factory


def scene():
    e = TaskEnv(make_base_factory('mock'), expert=Expert(), pov_size=128)
    e.reset('eat', 917)
    e.state.update(x=.5, y=64., z=.5, yaw=0., pitch=0., air=300., food=20.,
                   beef=1, meat=1, hand='beef')
    g = np.ones(GRID_CELLS, dtype=np.int8)
    for x in range(-8, 9):
        for z in range(-8, 9):
            g[grid_index(x, -1, z)] = 4
    e.priv = dict(grid=g, ray=None, entities=[])
    return e


def choose(e):
    a = e.expert.act(e.state, e.priv, e.mem, e.tracker)
    e.mem.decisions += 1
    e.mem.last_macro = a
    return a


@pytest.mark.parametrize('item', ['beef', 'chicken'])
def test_equip_at_full_food_and_eat_on_first_gap(item):
    e = scene()
    e.state.update(hand='wooden_sword', wooden_sword=1, beef=0)
    e.state[item] = 1
    e.expert.escape_yaw, e.expert.escape_until = 90, 12
    assert choose(e) == 'equip_meat'
    e.state['hand'] = item
    e.state['food'] = 19
    assert choose(e) == 'eat'


def test_keep_running_across_a_low_step_and_sweep_interval():
    e = scene()
    e.priv['grid'][grid_index(0, 0, 1)] = 4
    for _ in range(20):
        assert choose(e) == 'sprint_jump'
        e.state['z'] += 5
        e.priv['grid'][grid_index(0, 0, 1)] = 1


def test_real_stall_triggers_a_short_retry_then_reorientation():
    e = scene()
    assert choose(e) == 'sprint_jump'
    assert choose(e) == 'forward_jump'
    assert choose(e).startswith('turn_')


@pytest.mark.parametrize('hazard', ['wall', 'water', 'lava', 'pit'])
def test_choose_an_open_lane_before_a_hazard(hazard):
    e = scene()
    g = e.priv['grid']
    for x in range(-8, 9):
        if hazard == 'wall':
            g[grid_index(x, 1, 3)] = 5
        elif hazard == 'pit':
            g[grid_index(x, -1, 3)] = 1
        else:
            g[grid_index(x, -1, 3)] = 7 if hazard == 'water' else 8
    turns = {'turn_right':15, 'turn_left':-15, 'turn_right_big':60, 'turn_left_big':-60}
    assert choose(e) in turns
    for _ in range(4):
        e.state['yaw'] += turns[e.mem.last_macro]
        if choose(e) == 'sprint_jump':
            break
    assert e.mem.last_macro == 'sprint_jump'
    assert abs(e.state['yaw']) >= 60
    e.reset('eat', 918)
    assert e.expert.run_yaw is None
