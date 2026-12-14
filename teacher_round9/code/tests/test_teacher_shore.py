"""Cross only when boxed in, and remove only the top of a checked bank."""
import math
import unittest

import numpy as np

from mc_rl.expert import Expert
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.macros import MACRO_INDEX, action_mask, expand
from mc_rl.privileged import BLOCK_CODES as B, GRID_CELLS, grid_index
from mc_rl.tasks import TaskTracker, get_task
from mc_rl.teacher_navigation import Terrain


class ShoreTests(unittest.TestCase):
    def setUp(self):
        self.g = np.ones(GRID_CELLS, dtype=np.int8)
        self.s = dict(snapshot({}), x=.5, y=64., z=.5, yaw=0., pitch=30.,
                      ticks=0., wooden_sword=1, wooden_pickaxe=1, meat=2, food=20,
                      air=300, life=20, sky=1, hand="air")
        self.e = Expert()
        self.m = EpisodeMemory()
        self.m.observe(self.s)
        self.task = get_task("survive_day")
        self.e.reset(self.task)
        self.t = TaskTracker(self.task)
        self.t.start(self.s.copy(),self.m)
        self.ray = None

    def put(self,x,y,z,block):
        self.g[grid_index(x,y,z)] = B[block] if block else 0

    def act(self):
        self.s["ticks"] = self.m.ticks = self.m.ticks + 8
        a = self.e.act(self.s,dict(grid=self.g,entities=[],ray=self.ray),self.m,self.t)
        self.m.last_macro = a
        self.assertTrue(action_mask(self.s)[MACRO_INDEX[a]],a)
        for step in expand(a,self.s,8):
            dp, dy = step.get("camera",(0.,0.))
            self.s["pitch"] = max(-90., min(90., self.s["pitch"] + dp*8))
            self.s["yaw"] += dy*8
        return a

    def island(self):
        for x in range(-6,7):
            for z in range(-6,7):
                self.put(x,-1,z,"water")
        self.put(0,-1,0,"dirt")
        for x in (-1,0,1):
            for z in range(3,6):
                self.put(x,-1,z,"dirt")

    def test_dry_detour_wins_even_if_a_water_shortcut_exists(self):
        self.island()
        for z in range(4):
            self.put(1,-1,z,"dirt")
        t=Terrain(self.s,self.g)
        path=t.route((.5,64,3.5),.1,{},water=True)
        self.assertTrue(path)
        self.assertTrue(all(t.stand(*v) for v in path))
        self.assertNotIn((0,64,1),dict(t.neighbors(t.start)))

    def test_no_dry_exit_one_scan_then_commit_to_landing(self):
        self.island()
        moves=[]
        for i in range(18):
            moves.append(self.act())
            if moves[-1]=="forward_jump":
                break
        self.assertIn("forward_jump",moves)
        self.assertEqual(self.e.nav.note["replan"],"cross_water")
        self.assertGreaterEqual(self.e.bank[2],3.5)
        self.assertFalse(self.e.water_escape)
        self.assertGreaterEqual(len(moves),5)
        self.assertEqual(self.e.nav.note["path"][-1][2],3)
        self.assertTrue(any(v[2]==1 for v in self.e.nav.note["path"]))

    def test_no_known_landing_and_lava_are_not_crossings(self):
        self.island()
        for x in range(-6,7):
            self.put(x,-1,1,"lava")
        self.assertNotIn("forward_jump",[self.act() for _ in range(18)])
        for b in (None, "lava"):
            self.put(0,-1,1,b)
            t=Terrain(self.s,self.g)
            self.assertIsNone(t.route((.5,64,3.5),.1,{},water=True))

    def test_surface_contact_keeps_destination_until_two_dry_observations(self):
        self.island()
        for _ in range(18):
            if self.act()=="forward_jump":
                break
        dest = self.e.bank
        self.assertIsNotNone(dest)
        # Move the local grid origin one cell towards the landing.
        self.s.update(z=1.5)
        self.put(0,-1,0,"water")
        self.put(0,-1,-1,"dirt")
        self.put(0,-1,2,"dirt")
        self.act()
        self.assertTrue(self.e.water_escape)
        self.assertEqual(self.e.bank,dest)
        self.s.update(y=64.47)
        self.put(0,-1,0,"air")
        for _ in range(2):
            self.act()
            self.assertEqual(self.e.dry_steps,0)
        self.s.update(y=64.,z=3.5)
        self.put(0,-1,0,"dirt")
        self.assertEqual(self.act(),"sneak")
        self.act()
        self.assertFalse(self.e.water_escape)
        self.assertIsNone(self.e.bank)

    def test_two_high_wall_with_no_prior_memory(self):
        # A close wall, the lower block initially occluded by water. Ray
        # intersection is recomputed as the real camera macros change pitch.
        for material, delay in (("dirt",3), ("stone",6)):
            with self.subTest(material=material):
                self.setUp()
                self.put(0,0,0,"water")
                self.put(0,0,1,"dirt")
                self.put(0,1,1,material)
                self.s.update(z=.7,stuck=1,pitch=30.)
                self.m.last_macro="forward_jump"
                mined=0
                for i in range(28):
                    angle=math.radians(self.s["pitch"])
                    distance=.3/max(.001,math.cos(angle))
                    h=math.floor(1.62-distance*math.sin(angle))
                    self.ray=None
                    if h==0 or (h==1 and mined<delay):
                        self.ray=dict(hit="block",type="dirt" if h==0 else material,
                                      distance=distance)
                    move=self.act()
                    self.s["stuck"]=0
                    if move=="equip_pickaxe":
                        self.s["hand"]="wooden_pickaxe"
                    if move=="mine_hold":
                        self.assertEqual(h,1)
                        mined+=1
                        if mined==delay:
                            self.put(0,1,1,"air")
                    if move=="forward_jump":
                        break
                self.assertEqual(mined,delay)
                self.assertEqual(move,"forward_jump")
                self.assertEqual(self.e.nav.note["replan"],"climb_step")
                self.assertEqual(self.g[grid_index(0,0,1)],B["dirt"])

    def test_high_bank_route_ends_in_front_of_the_wall(self):
        self.island()
        for x in (-1,0,1):
            self.put(x,0,3,"dirt")
            self.put(x,1,3,"dirt")
        for _ in range(16):
            if self.act()=="forward_jump":
                break
        self.assertEqual(self.e.bank,(.5,66,3.5))
        self.assertEqual(self.e.nav.note["path"][-1],(0,64,2))
        self.assertEqual(self.m.last_macro,"forward_jump")

    def test_open_water_is_not_mistaken_for_dry_land(self):
        for x in range(-6,7):
            for z in range(-6,7):
                self.put(x,-1,z,"water")
        self.put(0,-1,0,"dirt")
        for _ in range(16):
            if self.act()=="forward_jump":
                break
        self.assertEqual(self.m.last_macro,"forward_jump")
        self.assertIsNone(self.e.bank)
        self.assertGreaterEqual(len(self.e.nav.note["path"]),3)
        self.assertTrue(all(self.e.nav.terrain.water_surface(*v)
                            for v in self.e.nav.note["path"]))

    def tall_bank(self,block="dirt"):
        # Foot Y=64 in contact with water. A two-high wall has a top at Y=66.
        self.put(0,0,0,"water")
        self.put(0,0,1,"dirt")
        self.put(0,1,1,block)
        self.ray=dict(hit="block",type=block,distance=.5/math.cos(math.radians(15)))
        self.s.update(stuck=2,pitch=15.)
        self.m.last_macro="forward_jump"
        # Like a prior look at the bank before falling into this water cell.
        # Feed the upper/lower faces through the ordinary sight filter.
        dry=self.g.copy()
        dry[grid_index(0,0,0)]=B["air"]
        for angle in (60.,-30.):
            self.e.sight.observe(dict(self.s,pitch=angle),dict(grid=dry))

    def test_mine_only_upper_dirt_and_wait_for_actual_step(self):
        self.tall_bank()
        self.assertEqual(self.act(),"mine_hold")
        self.assertEqual(tuple(self.e.nav.note["bank_block"]),(0,65,1))
        self.assertEqual(self.act(),"mine_hold")
        self.put(0,1,1,"air")
        self.ray=None
        self.assertEqual(self.act(),"forward_jump")
        self.assertEqual(self.e.nav.note["replan"],"climb_step")
        self.assertEqual(self.g[grid_index(0,0,1)],B["dirt"])
        self.assertTrue(self.e.water_escape)

    def test_stone_needs_pickaxe_and_dirt_uses_empty_hand(self):
        self.tall_bank("stone")
        self.assertEqual(self.act(),"equip_pickaxe")
        self.s["hand"]="wooden_pickaxe"
        self.assertEqual(self.act(),"mine_hold")
        self.setUp()
        self.tall_bank()
        self.s["hand"]="wooden_pickaxe"
        self.assertEqual(self.act(),"equip_air")
        self.s["hand"]="air"
        self.assertEqual(self.act(),"mine_hold")

    def test_never_cut_wrong_face_or_hazard(self):
        for case in ("low_air","lava","roof","one_high","wrong_ray","no_tool","unknown"):
            with self.subTest(case=case):
                self.setUp()
                self.tall_bank("stone" if case=="no_tool" else "dirt")
                if case=="low_air":self.s["air"]=225
                if case=="lava":self.put(1,1,1,"lava")
                if case=="roof":self.put(0,2,1,"stone")
                if case=="one_high":self.put(0,1,1,"air")
                if case=="wrong_ray":self.ray["distance"]=2.8
                if case=="no_tool":self.s["wooden_pickaxe"]=0
                if case=="unknown":self.put(0,0,1,None)
                # Feed exactly the known cells to isolate target validation.
                self.e.mem=self.m
                self.e.nav.observe(self.s,dict(grid=self.g),self.m.last_macro)
                self.assertNotIn(self.e._bank_step(self.s,dict(ray=self.ray),2),
                                 ("mine_hold","chop","equip_pickaxe"))

    def test_attempt_cap_and_reset(self):
        self.tall_bank()
        moves=[self.act() for _ in range(20)]
        self.assertIn("mine_hold",moves)
        self.assertLessEqual(moves.count("mine_hold"),12)
        self.e.reset(self.task)
        self.assertIsNone(self.e.bank_cut)
        self.assertIsNone(self.e.bank)
        self.assertEqual(self.e.nav.no_exit,0)
