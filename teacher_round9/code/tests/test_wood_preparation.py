import unittest
from types import SimpleNamespace

from mc_rl.expert import Expert
from mc_rl.features import snapshot
from mc_rl.mining_camp import MiningCamp
from mc_rl.tasks import get_task
from mc_rl.wood_preparation import WoodPreparation


class WoodPreparationTests(unittest.TestCase):
    def setUp(self):
        self.e=Expert();self.e.reset(get_task('survive_day'))
        self.c=MiningCamp();self.e.mining_camp=self.c;self.p=self.c.preparation
        self.s=dict(snapshot({}),x=.5,y=70.,z=.5,yaw=0.,pitch=0.,ticks=0.,stuck=0.,hand='air')
        self.mem=SimpleNamespace(last_macro='noop')
        self.e.mem=self.mem
        self.tracker=SimpleNamespace(events={})

    def test_startup_stock_includes_multiple_picks_table_and_raw_logs(self):
        minimum,preferred=self.p.requirements(self.s)
        self.assertEqual((minimum,preferred),(13,48))
        self.s.update(crafting_table=1,stick=8)
        self.assertEqual(self.p.requirements(self.s),(5,40))

    def test_twelve_logs_start_crafting_without_recollecting_spent_stock(self):
        self.s['log']=12
        self.assertEqual(self.c.act(self.e,self.s,{},self.mem,self.tracker),'craft_planks')
        self.assertTrue(self.p.collection_done)
        # Spending the first log on planks must not restart stock collection.
        self.s.update(log=11,planks=4,ticks=8)
        self.assertEqual(self.c.act(self.e,self.s,{},self.mem,self.tracker),'craft_planks')

    def test_wood_collection_neither_reduces_stock_nor_stops_at_old_deadlines(self):
        self.e.chop_toward=lambda *args:'forward'
        self.s['log']=4
        self.assertEqual(self.c.act(self.e,self.s,{},self.mem,self.tracker),'forward')
        for tick in (1800,2400,3000,10000,12992):
            self.s['ticks']=tick
            self.assertEqual(self.c.act(self.e,self.s,{},self.mem,self.tracker),'forward')
            self.assertEqual(self.c.phase,'supplies')
            self.assertIsNone(self.c.failure)

    def test_visible_same_column_is_kept_over_a_new_nearer_tree(self):
        nav=self.e.nav
        logs=[(0,1,3),(0,2,3)]
        self.p.select_column(self.s,{},logs,nav)
        chosen=self.p.select_column(self.s,{},logs+[(0,1,1)],nav)
        self.assertEqual(chosen,logs)
        self.assertEqual(self.p.column,(0,3))
        self.s['ticks']=248
        chosen=self.p.select_column(self.s,{},logs+[(0,1,1)],nav)
        self.assertEqual(self.p.column,(0,1))
        self.assertNotIn((0,3),[(int(self.s['x']+x),int(self.s['z']+z)) for x,y,z in chosen])

    def test_seen_drop_survives_camera_turn_but_expires(self):
        self.p.observe(self.s,{'entities':[dict(name='log',dx=0,dy=0,dz=2)]})
        self.s.update(ticks=8,yaw=90)
        self.p.observe(self.s,{})
        self.assertEqual(self.p.pickup(self.e,self.s,{}),'turn_left_big')
        self.s.update(ticks=128)
        self.assertIsNone(self.p.pickup(self.e,self.s,{}))
        self.assertIsNone(WoodPreparation().pickup(self.e,self.s,{}))

    def test_upward_check_requires_a_confirmed_disappeared_trunk_and_is_bounded(self):
        self.p.last_cut=(0,70,2);self.p.cut_at=0;self.s['ticks']=8
        self.assertIsNone(self.p.peek(self.e,self.s,{}))
        p={'observed':{(0,70,2):1}}
        self.assertEqual(self.p.peek(self.e,self.s,p),'look_up')
        self.assertEqual(self.p.peek(self.e,self.s,p),'look_up')
        self.assertIsNone(self.p.peek(self.e,self.s,p))

    def test_unconfirmed_workbench_is_not_attacked_and_packing_has_a_deadline(self):
        self.e.table_placements=1;self.s.update(table_near=1,table_offset=(0,.5,2))
        self.assertNotEqual(self.c.pack_startup_table(self.e,self.s,{}),'chop')
        self.s['ticks']=200
        self.assertIsNone(self.c.pack_startup_table(self.e,self.s,{}))
