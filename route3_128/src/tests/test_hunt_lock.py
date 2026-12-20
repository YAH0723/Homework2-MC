"""Isolated state transitions using only already-visible entity records."""
import unittest
from types import SimpleNamespace

from mc_rl.hunt_lock import HuntLock
from mc_rl.expert import Expert


class _Pilot(HuntLock):
    _turn_towards = Expert._turn_towards
    _pitch_towards = Expert._pitch_towards

    def __init__(self):
        self.reset_hunt()
        self.mem = SimpleNamespace(decisions=0, last_macro='')
        self.last_intent = None

    def note(self, phase, why, action):
        self.last_intent = action
        return action

    def walk(self, *args, **kw):
        return self.note('', '', 'forward')

    def explore_route(self, *args, **kw):
        return self.note('', '', 'sprint_jump')


def mob(z, eid=None, name='Cow'):
    e = dict(name=name, dx=0., dy=0., dz=float(z))
    if eid is not None:
        e['id'] = eid
    return e


class TestHuntLock(unittest.TestCase):
    def setUp(self):
        self.h = _Pilot()
        self.s = dict(x=0., y=64., z=0., yaw=0., pitch=0., wooden_sword=1,
                      hand='wooden_sword', food=20, meat=0)

    def step(self, *entities, ray=None):
        self.h.mem.decisions += 1
        move = self.h.forage(self.s, {'entities': entities, 'ray': ray})
        self.h.mem.last_macro = move
        return move

    def test_ids_survive_crossing_and_wrong_ray(self):
        self.step(mob(3, 1), mob(4, 2))
        move = self.step(mob(2, 2), mob(2.5, 1), ray=dict(type='Cow', distance=2, id=2))
        self.assertEqual(self.h.prey_id, 1)
        self.assertEqual(self.h.prey[1][2], 2.5)
        self.assertNotEqual(move, 'attack')
        self.step(mob(2.5, 2))
        self.assertEqual(self.h.prey_id, 1)
        self.assertIn('丢失', self.h.hunt_event)
        self.step(mob(1, 2), mob(3, 1))
        self.assertIn('重新捕获', self.h.hunt_event)
        self.assertEqual(self.h.prey_id, 1)

    def test_no_ids_match_by_world_position(self):
        self.step(mob(6))
        self.s['z'] = 2.
        self.step(mob(1), mob(4))
        self.assertEqual(self.h.prey, ('Cow', (0., 64., 6.)))
        self.step(mob(1, name='Pig'))
        self.assertEqual(self.h.prey[0], 'Cow')

    def test_attack_then_pickup_is_not_proof_of_inventory_gain(self):
        self.assertEqual(self.step(mob(2, 10), ray=dict(type='Cow', distance=2, id=10)),
                         'attack')
        self.step(mob(1, 20, 'porkchop'), mob(2, 21, 'beef'), mob(.8, 30))
        self.assertEqual(self.h.prey_id, 21)
        self.assertIn('捡肉', self.h.hunt_event)
        self.step(mob(.8, 30))
        self.assertEqual(self.h.prey[0], 'beef')
        self.h.reset_hunt()  # real inventory gain is checked by PilotRoute.observe_result
        self.assertIsNone(self.h.prey)
        self.assertIsNone(self.h.prey_id)

    def test_dagger_not_executing_attack(self):
        self.step(mob(2, 10), ray=dict(type='Cow', distance=2, id=10))
        self.h.mem.last_macro = 'turn_left'
        self.step(mob(2, 21, 'beef'))
        self.assertEqual(self.h.prey_id, 10)

    def test_timeout_and_cooldown_do_not_exclude_other_cows(self):
        self.step(mob(3, 1))
        for _ in range(20):
            self.step(mob(2, 2))
            self.assertEqual(self.h.prey_id, 1)
        self.step(mob(2, 2))
        self.assertIsNone(self.h.prey)
        self.step(mob(1, 1), mob(2, 2))
        self.assertEqual(self.h.prey_id, 2)

    def test_no_progress_changes_approach_without_switching_target(self):
        for _ in range(19):
            self.step(mob(5, 1))
        self.assertIn('换位', self.h.hunt_event)
        self.step(mob(5, 1),mob(1, 2))
        self.assertEqual(self.h.prey_id, 1)

    def test_recheck_after_strike_then_late_drop(self):
        self.step(mob(2, 10), ray=dict(type='Cow', distance=2, id=10))
        self.h.last_intent = None  # cleared when routing the next decision
        self.assertEqual(self.step(mob(1, 25, 'Sheep')), 'look_down')
        self.step(mob(1, 25, 'Sheep'), mob(2, 26, 'beef'))
        self.assertEqual(self.h.prey_id, 26)
        self.assertIn('捡肉', self.h.hunt_event)
