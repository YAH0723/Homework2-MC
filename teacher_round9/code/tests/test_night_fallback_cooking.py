import unittest
from types import SimpleNamespace
from mc_rl.expert import Expert
from mc_rl.features import snapshot
from mc_rl.mining_camp import MiningCamp
from mc_rl.tasks import get_task,NIGHT_TICK


class NightAndCooking(unittest.TestCase):
    def setUp(self):
        self.e=Expert();self.e.reset(get_task('survive_day'))
        self.c=MiningCamp();self.e.mining_camp=self.c
        self.s=dict(snapshot({}),x=.5,y=70.,z=.5,yaw=0.,pitch=0.,ticks=0,
                    wooden_pickaxe=1,wooden_sword=1,hand='air')
        self.m=SimpleNamespace(last_macro='noop');self.e.mem=self.m
        self.t=SimpleNamespace(events={})

    def test_night_without_coal_preempts_food_and_all_mining_phases(self):
        self.e._day_shelter=lambda *args:'sneak'
        for phase in ('supplies','food','daylight_cut','relocate','surface_repair','failed'):
            c=MiningCamp();c.phase=phase
            self.s['ticks']=NIGHT_TICK
            self.assertEqual(c.act(self.e,self.s,{},self.m,self.t),'sneak')
            self.assertEqual(c.phase,'emergency')
            self.assertEqual(c.retreat_reason,'night_without_coal')

    def test_emergency_persists_instead_of_resuming_ore_next_frame(self):
        self.e._day_shelter=lambda *args:'look_down'
        self.c.phase='daylight_cut';self.s['ticks']=NIGHT_TICK
        self.c.act(self.e,self.s,{},self.m,self.t)
        self.s['ticks']+=8
        self.assertEqual(self.c.act(self.e,self.s,{},self.m,self.t),'look_down')
        self.assertEqual(self.c.phase,'emergency')

    def test_existing_coal_at_night_enters_torch_recipe_without_pit(self):
        self.c.initialize(self.s);self.c.phase='daylight_cut'
        self.s.update(ticks=NIGHT_TICK,coal=1,stick=1)
        self.assertEqual(self.c.act(self.e,self.s,{},self.m,self.t),'craft_torch')
        self.assertEqual(self.c.phase,'first_light')

    def test_four_meat_required_and_three_does_not_end_hunt(self):
        self.c.phase='food';self.s.update(meat=3)
        self.e._route_encounter=lambda *a:None;self.e.nav.scout=lambda *a:'forward'
        self.assertEqual(self.c.act(self.e,self.s,{},self.m,self.t),'forward')
        self.assertEqual(self.c.phase,'food')
        self.s.update(meat=4);self.c.initialize(self.s)
        self.c.phase='food';self.s['sky']=0
        self.c.act(self.e,self.s,{'observed':{(0,69,0):4}},self.m,self.t)
        self.assertEqual(self.c.phase,'site')

    def test_cooking_counts_actual_production_and_consumption(self):
        cook=self.c.cooking
        self.s.update(raw_meat=4,beef=4,furnace_near=1,log=3)
        self.c.home=(0,70,0);self.c.route=lambda *a:None
        cook.observe(self.s,self.m)
        self.assertEqual(cook.action(self.c,self.e,self.s),'smelt_meat')
        self.s.update(cooked=1,cooked_beef=1,raw_meat=3,beef=3)
        cook.observe(self.s,SimpleNamespace(last_macro='smelt_meat'))
        self.assertEqual(cook.cooked,1)
        self.s.update(food=18,hand='air')
        self.assertEqual(cook.meal(self.s),'equip_meat')
        self.s['hand']='cooked_beef';cook.observe(self.s,self.m)
        self.assertEqual(cook.meal(self.s),'eat')
        self.s.update(cooked=0,cooked_beef=0,food=20)
        cook.observe(self.s,SimpleNamespace(last_macro='eat'))
        self.assertEqual(cook.eaten,1)
        self.assertIsNone(cook.meal(self.s))

    def test_failed_recipe_cannot_fake_cooking_or_loop_forever(self):
        cook=self.c.cooking;self.c.route=lambda *a:None;self.c.home=(0,70,0)
        self.s.update(raw_meat=1,beef=1,log=2,furnace_near=1)
        for _ in range(4):
            cook.observe(self.s,self.m)
            self.assertEqual(cook.action(self.c,self.e,self.s),'smelt_meat')
        cook.observe(self.s,self.m)
        self.assertIsNone(cook.action(self.c,self.e,self.s))
        self.assertEqual(cook.cooked,0)
