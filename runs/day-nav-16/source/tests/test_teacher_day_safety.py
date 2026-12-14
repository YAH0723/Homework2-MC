"""Closed-loop teacher regressions. No hidden terrain or evaluation seed lookup."""
import math
import unittest
import numpy as np

from mc_rl.expert import Expert
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.macros import MACRO_INDEX, action_mask, expand
from mc_rl.privileged import BLOCK_CODES as B, grid_index, GRID_CELLS
from mc_rl.tasks import get_task, TaskTracker


class DaySafety(unittest.TestCase):
    def setUp(self):
        self.s = dict(snapshot({}), x=.5,y=64.,z=.5,yaw=0.,pitch=20.,ticks=0,
                      wooden_sword=1,wooden_pickaxe=1,food=20,meat=0,
                      life=20,air=300,sky=1,dirt=3,hand="wooden_sword")
        self.g = np.ones(GRID_CELLS, dtype=np.int8)
        for x in range(-10,11):
            for z in range(-10,11):
                self.put(x,-1,z,"dirt")
        self.e=Expert()
        self.m=EpisodeMemory()
        self.m.observe(self.s)
        task=get_task("survive_day")
        self.e.reset(task)
        self.t=TaskTracker(task)
        self.t.start(self.s.copy(),self.m)
        self.cow=dict(name="Cow",dx=0.,dy=0.,dz=2.)
        self.ray=None

    def put(self,x,y,z,material):
        self.g[grid_index(x,y,z)] = B[material] if material else 0

    def act(self,*entities):
        self.s["ticks"]=self.m.ticks=self.m.ticks+8
        self.t.state=self.s.copy()
        self.t.prev=self.s.copy()
        action=self.e.act(self.s,dict(grid=self.g,entities=entities,ray=self.ray),self.m,self.t)
        self.assertTrue(action_mask(self.s)[MACRO_INDEX[action]],action)
        self.m.last_macro=action
        for item in expand(action,self.s,8):
            pitch,yaw=item.get("camera",(0,0))
            self.s["pitch"]=max(-90.,min(90.,self.s["pitch"]+pitch*8))
            self.s["yaw"]+=yaw*8
            if "equip" in item:
                self.s["hand"]=item["equip"]
        return action

    def test_lost_prey_does_not_loop_or_fake_a_pickup(self):
        self.act()
        old=self.e.nav.coal.heading
        self.act(self.cow)
        self.assertEqual(self.e.day_stage,"food")
        turns=0
        for i in range(22):
            a=self.act()
            if self.e.day_stage!="food":
                break
            turns+=a=="turn_right_big" and self.e.day_reason=="scan_last_sighting"
        self.assertEqual(self.e.day_stage,"coal")
        self.assertIsNone(self.e.last_prey)
        self.assertEqual(self.e.nav.coal.heading,old)
        self.assertLessEqual(turns,5)
        self.assertIn("hunt_lost",self.e.nav.note)
        self.assertNotIn("hunt_collected",self.e.nav.note)

    def test_brief_occlusion_and_meat_remain_distinct(self):
        self.ray=dict(hit="entity",type="Cow",distance=1.5)
        self.assertEqual(self.act(self.cow),"attack")
        self.ray=None
        for i in range(6):
            self.act()
            self.assertEqual(self.e.day_stage,"food")
        self.s.update(yaw=0.,pitch=30.)
        self.act(dict(self.cow,name="beef",dz=1.6))
        self.assertEqual(self.e.day_reason,"collect_meat")
        self.s.update(meat=1,beef=1)
        self.act()
        self.assertEqual(self.e.nav.note["hunt_collected"],"beef")
        self.assertNotIn("hunt_lost",self.e.nav.note)

    def shaft(self,depth=3,x=.5,z=.5):
        self.s.update(x=x,z=z,sky=0,pitch=85.,hand="air")
        self.m.ticks=10000
        self.m.last_macro="dig_down"
        self.e.shaft_anchor=self.t.dig_anchor=(x,64.+depth,z)
        self.t.shaft_depth=depth
        self.ray=dict(hit="block",type="dirt",distance=1.626)
        for a,b in ((0,1),(0,-1),(-1,0),(1,0)):
            for j in range(3):
                self.put(a,j,b,"dirt")

    def test_airborne_and_second_dig(self):
        self.shaft(2)
        self.s["y"]=64.2315
        self.assertEqual(self.act(),"sneak")
        self.assertNotEqual(self.e.day_stage,"wait")
        self.s["y"]=64.
        moves=[]
        for _ in range(16):
            moves.append(self.act())
            if moves[-1]=="mine_hold":
                break
        self.assertNotIn("dig_down",moves)
        self.assertIn("mine_hold",moves)
        self.assertEqual(len(expand("mine_hold",self.s,8)),1)

    def test_fall_to_tunnel_never_seals(self):
        self.shaft(7)
        for j in (0,1):
            self.put(0,j,1,"air")
        self.s.update(life=19.)
        for _ in range(10):
            self.assertNotIn(self.act(),("seal_above","dig_down","mine_hold"))
            self.assertNotEqual(self.e.day_stage,"wait")
        self.assertIsNone(self.e.shaft_anchor)
        self.assertFalse(self.e.committed)

    def test_side_opening_or_unknown_even_at_nominal_depth(self):
        for gap in ("air","water","lava",None):
            for level in (0,1):
                with self.subTest(gap=gap,level=level):
                    self.setUp()
                    self.shaft()
                    self.put(0,level,-1,gap)
                    for _ in range(19):
                        self.assertNotIn(self.act(),("seal_above","dig_down","mine_hold"))
                        self.assertNotEqual(self.e.day_stage,"wait")
                    self.assertFalse(self.e.committed)

    def test_intact_walls_real_roof_then_wait(self):
        for x,z in ((.5,.5),(.32,.69),(.68,.31)):
            with self.subTest(x=x,z=z):
                self.setUp()
                self.shaft(3,x,z)
                for _ in range(20):
                    a=self.act()
                    if a=="seal_above":
                        break
                    self.assertNotIn(a,("dig_down","mine_hold"))
                    self.assertNotEqual(self.e.day_stage,"wait")
                self.assertEqual(a,"seal_above")
                self.assertEqual(len(self.e.nav.note["shaft_walls"]),8)
                self.s["sealed"]=self.m.sealed=1
                self.put(0,2,0,"dirt")
                self.assertEqual(self.act(),"sneak")
                self.assertEqual(self.e.day_stage,"wait")
                self.s.update(life=13.,damage_recent=7.)
                self.act()
                self.assertNotEqual(self.e.day_stage,"wait")
                self.assertFalse(self.e.committed)

    def test_old_seal_count_does_not_prove_this_roof(self):
        self.shaft()
        self.s["sealed"]=self.m.sealed=1
        for _ in range(25):
            a=self.act()
            self.assertNotEqual(self.e.day_stage,"wait")
            if a=="seal_above":
                break
        self.assertEqual(a,"seal_above")
        self.s["sealed"]=self.m.sealed=2
        self.act()
        self.assertNotEqual(self.e.day_stage,"wait")
        self.e.reset(self.t.task)
        self.assertIsNone(self.e.shaft_anchor)
        self.assertIsNone(self.e.last_prey)


    def test_blocked_visible_prey_does_not_lock_forever(self):
        far=dict(self.cow,dz=4.)
        for _ in range(28):
            self.s.update(yaw=0.,pitch=15.)
            self.act(far)
            if "hunt_lost" in self.e.nav.note:
                break
        self.assertEqual(self.e.nav.note["hunt_lost"]["reason"],"no_progress")
        self.assertEqual(self.e.day_stage,"coal")
        self.s.update(yaw=0.,pitch=15.)
        self.act(far)
        self.assertNotEqual(self.e.day_stage,"food")
        self.s.update(yaw=0.,pitch=15.)
        self.act(dict(far,name="Sheep"))
        self.assertEqual(self.e.last_prey[1],"Sheep")
        self.e.reset(self.t.task)
        self.assertIsNone(self.e.prey_retry)

    def test_relocate_on_flat_tunnel_floor_preserves_course_anchor(self):
        self.shaft(7)
        anchor=self.t.dig_anchor
        self.s.update(sky=0)
        self.ray=None
        # Model an open passage with known ground. Movement is applied only
        # after an actual forward action, with an assumed 1.6 block stride.
        for a,b in ((0,1),(0,-1),(-1,0),(1,0)):
            for h in range(3):self.put(a,h,b,"air")
        for i in range(28):
            move=self.act()
            if i==0:self.assertEqual(self.e.nav.note["unsafe_shaft"],"unexpected_drop")
            if move=="dig_down":
                break
            self.assertNotIn(move,("seal_above","mine_hold"))
            self.assertNotEqual(self.e.day_stage,"wait")
            if move=="forward":
                yaw=math.radians(self.s["yaw"])
                self.s["x"]-=1.6*math.sin(yaw)
                self.s["z"]+=1.6*math.cos(yaw)
        self.assertEqual(move,"dig_down")
        self.assertGreaterEqual(math.dist((.5,.5),(self.s["x"],self.s["z"])),2.)
        self.assertEqual(self.e.shaft_anchor[1],64.)
        self.assertEqual(self.t.dig_anchor,anchor)
        self.assertIsNone(self.e.bad_shaft)

    def test_cannot_mine_an_unchecked_floor(self):
        for case in ("missing","side_ray","no_tool","wrong_type"):
            with self.subTest(case=case):
                self.setUp()
                self.shaft(2)
                self.act()
                if case=="missing":self.ray=None
                if case=="side_ray":self.ray["distance"]=.45
                if case=="wrong_type":self.ray["type"]="stone"
                if case=="no_tool":
                    self.s["wooden_pickaxe"]=0
                    self.put(0,-1,0,"stone")
                    self.ray["type"]="stone"
                self.assertNotIn(self.act(),("mine_hold","dig_down"))

