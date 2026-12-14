"""What the teacher may know at the actual act() boundary."""
import unittest
import numpy as np

from mc_rl.expert import Expert
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, grid_index
from mc_rl.tasks import TaskTracker, get_task
from mc_rl.teacher_sight import TeacherSight, SUPPORT


class SightTests(unittest.TestCase):
    def setUp(self):
        self.g = np.ones(GRID_CELLS,dtype=np.int8)
        for x in range(-10,11):
            for z in range(-10,11):
                self.g[grid_index(x,-1,z)] = BLOCK_CODES["dirt"]
        self.s = dict(snapshot({}),x=.5,y=64.,z=.5,yaw=0.,pitch=20.,ticks=0,
                      wooden_sword=1,wooden_pickaxe=1,food=20,meat=0)
        self.mem = EpisodeMemory()
        self.mem.observe(self.s)
        self.t = TaskTracker(get_task("survive_day"))
        self.t.start(self.s,self.mem)
        self.e = Expert()
        self.e.reset(get_task("survive_day"))

    def view(self, *objects):
        return self.e.sight.observe(self.s,dict(grid=self.g,entities=objects))

    def act(self,tick,*objects):
        self.s["ticks"]=self.mem.ticks=tick
        return self.e.act(self.s,dict(grid=self.g,entities=objects),self.mem,self.t)

    def test_cannot_target_animal_behind_beside_or_beyond_range(self):
        for x,z in [(1,-3), (5,1), (0,8), (-7,-20)]:
            self.act(0,dict(name="Cow",dx=x,dy=0,dz=z))
            self.assertFalse(self.e.sight.audit["entities"])
            self.assertNotIn(self.e.nav.note.get("kind"),("animal","last_seen"))
        self.s["pitch"] = 85
        self.assertFalse(self.view(dict(name="Cow",dx=0,dy=0,dz=4))["entities"])

    def test_trunk_blocks_pig_and_coal_until_seen(self):
        self.g[grid_index(0,1,4)] = 6
        pig = dict(name="Pig",dx=0,dy=0,dz=6)
        for x in [-1,0,1]:
            for y in range(4):
                self.g[grid_index(x,y,1)] = 2
        v = self.view(pig)
        self.assertIsNone(v["nearest_animal"])
        self.assertEqual(v["grid"][grid_index(0,1,4)],0)
        self.assertTrue(v["logs"])
        self.act(0,pig)
        self.assertNotEqual(self.e.nav.note.get("kind"),"animal")
        for y in range(4):
            self.g[grid_index(0,y,1)] = 1
        v = self.view(pig)
        self.assertEqual(v["grid"][grid_index(0,1,4)],6)
        self.g[grid_index(0,1,4)] = 1
        self.act(8,pig)
        self.assertEqual(self.e.nav.note["entity"],"Pig")

    def test_memory_never_tracks_unseen_motion_or_harvestable_blocks(self):
        cow = dict(name="Cow",dx=0.,dy=0.,dz=4.)
        self.g[grid_index(2,1,4)] = 2
        self.act(8,cow)
        goal = self.e.nav.note["goal"]
        self.s["yaw"]=180
        self.g[grid_index(2,1,4)] = 6
        self.act(16,dict(cow,dx=2.))
        self.assertEqual(self.e.nav.note["kind"],"last_seen")
        self.assertEqual(self.e.nav.note["goal"],goal)
        v=self.view()
        self.assertFalse(v["logs"])
        self.assertEqual(v["grid"][grid_index(2,1,4)],SUPPORT)
        self.act(80,dict(cow,dx=2.))
        self.assertEqual(self.e.day_stage,"food")
        self.assertEqual(self.e.last_prey,(8,"Cow",goal))
        self.s["ticks"]=300
        self.assertEqual(self.view()["grid"][grid_index(2,1,4)],0)
        self.e.reset(get_task("survive_day"))
        self.assertFalse(self.e.sight.memory)
        self.assertIsNone(self.e.last_prey)

    def test_underground_ore_and_obscured_drops_do_not_affect_action(self):
        self.g[grid_index(0,-2,3)] = 6
        for y in range(3):
            self.g[grid_index(0,y,2)] = 3
        raw = self.g.copy()
        item=dict(name="beef",dx=0,dy=0,dz=4)
        self.assertFalse(self.view(item)["entities"])
        self.assertEqual(self.e.sight.audit["coal"],0)
        a = self.act(0,item)
        np.testing.assert_array_equal(self.g,raw)
        self.e.reset(get_task("survive_day"))
        self.g[grid_index(0,-2,3)] = 5
        self.assertEqual(a,self.act(0))

    def test_first_batch_is_fifteen_before_crafting(self):
        self.s.update(wooden_sword=0,wooden_pickaxe=0,log=3)
        self.act(500)
        self.assertEqual(self.e.day_reason,"morning_reserve")
        for tick,logs in ((510,6),(1461,10),(3300,14)):
            self.s["log"]=logs
            self.act(tick,dict(name="Cow",dx=0,dy=0,dz=2))
            self.assertEqual(self.e.day_reason,"morning_reserve")
        self.s["log"]=15
        self.assertEqual(self.act(3310),"craft_planks")
        self.s.update(log=14,planks=4)
        self.assertEqual(self.act(3318),"craft_planks")
        self.s.update(log=12,planks=12)
        self.assertEqual(self.act(3334),"craft_stick")
        self.s.update(log=5,planks=0)
        self.act(10800)
        self.assertNotEqual(self.e.day_stage,"wood")

    def test_scout_changes_heading_without_entities(self):
        moves=[]
        for i in range(12):
            self.s["z"] = i+.5
            moves.append(self.act(i*8))
        from mc_rl.macros import WALK_TURNS
        self.assertIn("walk_turn_left" if WALK_TURNS else "turn_left_big", moves)
        self.assertIsNone(self.e.last_prey)

    def test_mock_still_respects_cone_and_range(self):
        v = self.e.sight.observe(self.s,dict(logs=[(0,1,2),(0,1,-3),(0,1,12)],
               entities=[dict(name="Pig",dx=0,dy=0,dz=-4)]))
        self.assertEqual(v["logs"],[(0,1,2)])
        self.assertFalse(v["entities"])
        self.assertIsNone(v["grid"])

    def test_return_to_actual_surface_and_reject_brief_skylight(self):
        self.s.update(sky=1, x=.5, y=68, z=5.5)
        self.act(0)
        self.s.update(sky=0, x=.5, y=65, z=.5)
        self.act(112)
        self.assertEqual(self.e.nav.note["source"], "surface_memory")
        self.assertEqual(self.e.nav.note["entry"],(.5,68,5.5))
        self.s.update(sky=1)
        self.act(120)
        self.assertEqual(self.e.nav.outside,(.5,68,5.5))
        self.e.reset(get_task("survive_day"))
        self.assertIsNone(self.e.nav.outside)

    def test_break_pitch_reversal_without_removing_normal_aiming(self):
        self.e.nav.lock = ("log",0,65,3)
        for i,a in enumerate(["look_down","look_up"]*2):
            self.mem.last_macro = a
            self.s["pitch"] = 15 if i%2==0 else 0
            action = self.act(100+i*8)
        self.assertEqual(self.e.nav.note["replan"],"lost_lock")
        self.assertEqual(action,"turn_right_big")
        self.assertIn(("log",0,65,3),self.e.nav.avoid)
