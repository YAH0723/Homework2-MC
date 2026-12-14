"""Local dry-land preferences and recovery after a dig at a block edge."""
import math
import unittest

import numpy as np

from mc_rl.expert import Expert
from mc_rl.features import snapshot
from mc_rl.macros import expand
from mc_rl.privileged import BLOCK_CODES as B, GRID_CELLS, grid_index
from mc_rl.tasks import get_task
from mc_rl.teacher_navigation import Navigator, Terrain
from mc_rl.teacher_sight import TeacherSight


class InlandTests(unittest.TestCase):
    def setUp(self):
        self.s = dict(snapshot({}), x=.5, y=64., z=.5, pitch=25., yaw=0.,
                      life=20, sky=1, ticks=800, wooden_pickaxe=1)
        self.g = np.ones(GRID_CELLS, dtype=np.int8)
        self.fill(lambda x, z: "dirt")

    def fill(self, material):
        for x in range(-10,11):
            for z in range(-10,11):
                self.g[grid_index(x,-1,z)] = B[material(x,z)]

    def test_visible_river_on_either_side_biases_scout_inland(self):
        for side in (-1,1):
            for distance in (1,2):
                with self.subTest(side=side, distance=distance):
                    self.fill(lambda x,z: "water" if side*x >= distance else "dirt")
                    p = TeacherSight().observe(self.s,dict(grid=self.g))
                    n = Navigator()
                    n.observe(self.s,p,None)
                    n.roam = (.5,64,5.5)
                    n.scout(self.s,p,coal=True)
                    self.assertTrue(n.note["bank_reselect"])
                    self.assertLess((n.note["goal"][0]-.5)*side,0)
                    self.assertEqual(n.coal.heading,0.)
                    self.assertLess(n.note["water_distance"],3.)

    def test_hidden_water_does_not_change_the_bearing(self):
        for x in range(-5,6):
            self.g[grid_index(x,-1,-1)] = B["water"]
        p = TeacherSight().observe(self.s,dict(grid=self.g))
        n = Navigator()
        n.observe(self.s,p,None)
        self.assertFalse(n.terrain.has_water)
        self.assertEqual(n.scout(self.s,p,coal=True),"forward")
        self.assertNotIn("water_distance",n.note)

    def test_only_dry_corridor_remains_usable(self):
        self.fill(lambda x,z: "water" if x else "dirt")
        t = Terrain(self.s,self.g)
        self.assertEqual(t.route((.5,64,4.5),.1,{}),[(0,64,z) for z in range(1,5)])
        n = Navigator()
        n.observe(self.s,dict(grid=self.g),None)
        self.assertEqual(n.scout(self.s,dict(grid=self.g),coal=True),"forward")

    def test_avoid_glance_towards_shore_and_prefer_dry_site(self):
        self.fill(lambda x,z: "water" if x>=2 else "dirt")
        e = Expert()
        e.reset(get_task("survive_day"))
        e.nav.observe(self.s,dict(grid=self.g),None)
        self.assertTrue(e.nav._lane(self.s,0,-30))
        self.assertIsNone(e.nav._lane(self.s,0,-30,inland=True))
        self.assertTrue(e._near_bank(self.s))
        self.assertFalse(e._near_bank(dict(self.s,ticks=e.hunt_until)))
        self.assertFalse(e._near_bank(dict(self.s,life=6)))

    def hole(self):
        for h in (-1,-2):
            self.g[grid_index(0,h,0)] = B["air"]
        self.g[grid_index(0,-3,0)] = B["dirt"]

    def test_rim_support_is_not_a_substitute_for_a_landing(self):
        self.hole()
        for s in (self.s,dict(self.s,x=.79,y=64.23)):
            t = Terrain(s,self.g)
            self.assertFalse(t.rim)
            self.assertEqual(t.start[1],62)
        for block in ("water","lava","air"):
            self.g[grid_index(1,-1,0)] = B[block]
            self.assertFalse(Terrain(dict(self.s,x=.79),self.g).rim)

    def test_turn_toward_checked_support_before_leaving_a_rim(self):
        self.hole()
        for dx,dz in ((-1,0),(1,0),(0,1),(0,-1)):
            with self.subTest(dx=dx,dz=dz):
                s = dict(self.s,x=.5+dx*.27,z=.5+dz*.27,pitch=85.,
                         yaw=math.degrees(math.atan2(dx,-dz)))
                e = Expert()
                e.reset(get_task("survive_day"))
                e.bad_shaft = (s["x"],s["z"])
                last = "sneak"
                for i in range(6):
                    p = e.sight.observe(s,dict(grid=self.g))
                    e.nav.observe(s,p,last)
                    a = e._relocate_shaft(s,p)
                    self.assertEqual(e.nav.terrain.start[1],64)
                    self.assertEqual(e.nav.note["replan"],"step_off_rim")
                    if a=="forward":
                        break
                    self.assertTrue(a.startswith(("turn_","look_")))
                    for step in expand(a,s,8):
                        dp,dy = step.get("camera",(0.,0.))
                        s["pitch"] += dp*8
                        s["yaw"] += dy*8
                    s["ticks"] += 8
                    last = a
                self.assertEqual(a,"forward")
                self.assertEqual(e.nav.edge[1],(dx,64,dz))
                self.assertLessEqual(i,4)
