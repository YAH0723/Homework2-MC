"""Meal-plan metadata regression. No MineRL environment or replay is started."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from mc_rl.teachers import TEACHERS


class MealPlanTests(unittest.TestCase):
    def decide(self, task, food=19, meat=3, hand='wooden_sword', blocked=False):
        expert = SimpleNamespace(
            mem=SimpleNamespace(ticks=10176),
            field=SimpleNamespace(settle=Mock(return_value=None)),
            feedback=SimpleNamespace(blocked=Mock(return_value=blocked)),
            shelter_tick=12000, hunt_until=10500, prey=None, wall=None,
            hunt_candidate=Mock(return_value=None),
            _recent_lead=Mock(return_value=None),
            eat=lambda state: 'eat' if state['hand'] == 'beef' else 'equip_meat',
        )

        def note(phase, reason, macro):
            expert.route_phase = phase
            expert.route_reason = reason
            expert.last_intent = macro
            return macro

        expert.note = note
        teacher = TEACHERS[task](expert)
        expert.teacher = teacher
        teacher.travel = Mock(return_value='forward')
        state = dict(life=17.499998, food=food, hand=hand, meat=meat,
                     torch=4, coal=0, stick=2, log=0, planks=0,
                     wooden_sword=1, wooden_pickaxe=2)
        # PilotRoute clears this field at the start of each decision.
        teacher.plan = ''
        macro = teacher.choose(state, {}, SimpleNamespace())
        self.assertIs(type(teacher), TEACHERS[task])
        self.assertTrue(teacher.plan, 'collector requires a nonempty plan')
        return macro, teacher, expert

    def test_hunger19_equips_meat_with_plan(self):
        for task in ('survive_day', 'nightfall'):
            with self.subTest(task=task):
                macro, teacher, expert = self.decide(task)
                self.assertEqual(macro, 'equip_meat')
                self.assertEqual(expert.route_phase, '进食')
                self.assertEqual(expert.last_intent, macro)

    def test_hunger19_eats_held_meat_with_plan(self):
        for task in ('survive_day', 'nightfall'):
            with self.subTest(task=task):
                macro, teacher, expert = self.decide(task, hand='beef')
                self.assertEqual(macro, 'eat')
                self.assertEqual(expert.route_phase, '进食')
                self.assertEqual(expert.last_intent, macro)

    def test_hunger18_keeps_priority_meal(self):
        for task in ('survive_day', 'nightfall'):
            with self.subTest(task=task):
                macro, teacher, expert = self.decide(task, food=18)
                self.assertEqual(macro, 'equip_meat')
                self.assertEqual(teacher.plan, '优先进食')

    def test_full_stomach_keeps_patrol(self):
        for task in ('survive_day', 'nightfall'):
            with self.subTest(task=task):
                macro, teacher, expert = self.decide(task, food=20)
                self.assertEqual(macro, 'forward')
                self.assertEqual(teacher.plan, '白天巡查')

    def test_no_meat_keeps_patrol(self):
        for task in ('survive_day', 'nightfall'):
            with self.subTest(task=task):
                macro, teacher, expert = self.decide(task, meat=0)
                self.assertEqual(macro, 'forward')
                self.assertEqual(teacher.plan, '白天巡查')

    def test_blocked_meal_keeps_patrol(self):
        for task in ('survive_day', 'nightfall'):
            with self.subTest(task=task):
                macro, teacher, expert = self.decide(task, blocked=True)
                self.assertEqual(macro, 'forward')
                self.assertEqual(teacher.plan, '白天巡查')


if __name__ == '__main__':
    unittest.main()
