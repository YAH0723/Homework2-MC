import unittest
from mc_rl.entity_blocker import EntityBlocker
from mc_rl.privileged import _build_handlers, ENTITY_CODES, extract


class EntityBlockerTest(unittest.TestCase):
    def setUp(self):
        self.guard=EntityBlocker()
        self.s=dict(ticks=0,x=0.,z=0.,wooden_sword=1,hand='wooden_sword')
        self.p=dict(ray=dict(hit='entity',type='Horse',distance=.8))

    def step(self,t,proposal='turn_right',priv=None,enabled=True):
        self.s['ticks']=t
        return self.guard.decide(self.s,self.p if priv is None else priv,proposal,enabled)

    def test_rotating_stationary_at_horse_triggers_attack(self):
        self.assertIsNone(self.step(0))
        self.assertIsNone(self.step(8,'turn_left'))
        self.assertEqual(self.step(16),'attack')
        self.assertEqual(self.guard.note['resume_proposal'],'turn_right')

    def test_passing_horse_does_not_trigger_attack(self):
        for t in range(0,80,8):
            self.s['x']+=.5
            self.assertIsNone(self.step(t,'forward'))

    def test_sword_equipped_before_attack(self):
        self.s['hand']='wooden_pickaxe'
        for t in (0,8):self.step(t)
        self.assertEqual(self.step(16),'equip_sword')
        self.s['hand']='wooden_sword'
        self.assertEqual(self.step(24),'attack')

    def test_no_sword_can_push_with_empty_hand(self):
        self.s.update(wooden_sword=0,hand='air')
        for t in (0,8):self.step(t)
        self.assertEqual(self.step(16),'attack')

    def test_recovery_does_not_oscillate_between_sword_and_pickaxe(self):
        self.s['hand']='wooden_pickaxe'
        for t in (0,8):self.step(t)
        self.assertEqual(self.step(16),'equip_sword')
        self.s['hand']='wooden_sword'
        self.assertEqual(self.step(24,'equip_pickaxe'),'attack')
        self.assertIsNone(self.step(40,'equip_pickaxe',dict(ray=dict(hit='block',type='coal_ore',distance=2.))))

    def test_missing_observation_does_not_change_task(self):
        self.assertIsNone(self.guard.decide({},self.p,'forward'))

    def test_disappearing_blocker_releases_original_task(self):
        for t in (0,8,16):self.step(t)
        self.assertIsNone(self.step(32,'mine_hold',dict(ray=dict(hit='block',type='coal_ore',distance=2.))))

    def test_loot_far_entities_and_deliberate_wait_are_ignored(self):
        for ray in (dict(hit='entity',type='coal',distance=.5),dict(hit='entity',type='Horse',distance=4.),
                    dict(hit='block',type='coal_ore',distance=.5)):
            for t in (0,8,16,24):self.assertIsNone(self.step(t,priv=dict(ray=ray)))
        for t in (32,40,48):self.assertIsNone(self.step(t,'sneak'))

    def test_burst_has_limit_and_disabled_recovery_resets(self):
        for t in (0,8):self.step(t)
        self.assertEqual([self.step(t) for t in range(16,112,16)],['attack']*6)
        self.assertIsNone(self.step(112))
        self.assertEqual(self.guard.note['event'],'entity_blocker_cooldown')
        self.assertIsNone(self.step(120,enabled=False))
        self.assertIsNone(self.guard.anchor)

    def test_duplicate_observation_is_not_collision_evidence(self):
        for _ in range(5):self.assertIsNone(self.step(0))
        self.assertIsNone(self.step(16))

    def test_horse_sensor_is_distinct_from_loot_and_predators(self):
        _,entity,ray=_build_handlers()
        encoded=entity().from_hero(dict(XPos=0,YPos=0,ZPos=0,priv_entities=[dict(name='Horse',x=0,y=0,z=1.)]))
        self.assertEqual(encoded[0,0],ENTITY_CODES['Horse'])
        self.assertEqual(ray().from_hero(dict(LineOfSight=dict(hitType='entity',type='Horse',distance=.8,inRange=True)))[1],21)
