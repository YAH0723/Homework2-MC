"""Synthetic full-day teacher checks. No map-dependent choices."""
import unittest
from unittest.mock import patch
import numpy as np
from mc_rl.expert import Expert
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, grid_index
from mc_rl.tasks import get_task, TaskTracker
from mc_rl.teacher_navigation import Navigator, Terrain


class TreeAndTravel(unittest.TestCase):
    def setUp(self):
        self.g = np.ones(GRID_CELLS,dtype=np.int8)
        for x in range(-10,11):
            for z in range(-10,11):
                self.put(x,-1,z,"dirt")
        self.p = dict(grid=self.g,entities=[],logs=[],ray=None)
        self.s = dict(snapshot({}),x=.5,y=64.,z=.5,pitch=15.,yaw=0.,ticks=0)
        self.e = Expert()
        self.task = get_task("survive_day")
        self.e.reset(self.task)
        self.m = EpisodeMemory()
        self.m.observe(self.s)
        self.t = TaskTracker(self.task)
        self.t.start(self.s,self.m)

    def put(self,x,y,z,block):
        self.g[grid_index(x,y,z)]=BLOCK_CODES[block]

    def act(self):
        self.s["ticks"]=self.m.ticks=self.m.ticks+8
        a=self.e.act(self.s,self.p,self.m,self.t)
        self.m.last_macro=a
        return a

    def test_leaves_are_a_hint_only_then_confirm_nearby_trunk(self):
        self.put(0,2,5,"leaves")
        self.act()
        self.assertEqual(self.e.nav.lock,("leaves",0,66,5))
        self.assertEqual(self.e.nav.note["tree_source"],"visible")
        self.put(1,1,5,"log")
        self.act()
        self.assertEqual(self.e.nav.lock,("log",1,65,5))
        self.assertEqual(self.s["log"],0)
        self.e.reset(self.task)
        self.assertIsNone(self.e.nav.lock)
        self.assertIsNone(self.e.tree_progress)

    def test_keep_location_when_view_changes_no_previous_scout(self):
        self.e.nav.roam = (.5,64.,-4.5)
        self.put(0,1,5,"log")
        self.act()
        target=self.e.nav.lock
        self.assertEqual(target,("log",0,65,5))
        self.assertIsNone(self.e.nav.roam)
        self.s.update(yaw=90.)
        self.put(0,1,5,"air")  # hidden change must not affect memory
        self.put(-2,1,0,"log")
        self.p["ray"] = dict(hit="block",type="log",distance=1.5)
        a=self.act()
        self.assertEqual(self.e.nav.lock,target)
        self.assertEqual(self.e.nav.note["tree_source"],"memory")
        self.assertNotIn(a,("chop","back"))
        self.s.update(yaw=0.)
        self.p["ray"]=None
        self.act()
        self.assertNotEqual(self.e.nav.lock,target)

    def test_approach_high_trunk_after_losing_it_above_camera(self):
        self.s.update(pitch=15.)
        self.put(0,3,5,"log")
        self.act()
        self.assertEqual(self.e.nav.lock,("log",0,67,5))
        # Same world tree now above the top edge of the view.
        self.s.update(z=3.5,pitch=30.)
        self.put(0,3,5,"air")
        self.put(0,3,2,"log")
        self.assertEqual(self.act(),"look_up")
        self.assertEqual(self.e.nav.note["tree_source"],"memory")
        self.assertEqual(self.e.nav.note["tree"],(.5,67.5,5.5))

    def test_clear_leaves_before_turning_without_losing_trunk(self):
        self.s.update(pitch=0.)
        self.put(0,1,3,"leaves")
        self.put(-2,1,4,"log")
        self.p["ray"]=dict(hit="block",type="leaves",distance=2.5)
        self.assertEqual(self.act(),"mine_hold")
        self.assertEqual(self.e.nav.note["clear_leaf"],(0,65,3))
        self.assertEqual(self.e.nav.lock,("log",-2,65,4))
        self.put(0,1,3,"air")
        self.put(0,1,4,"leaves")
        self.p["ray"]["distance"]=3.5
        self.assertEqual(self.act(),"mine_hold")
        self.assertEqual(self.e.nav.note["leaf_attempt"],1)
        self.s["yaw"]=30.
        self.p["ray"]=dict(hit="block",type="log",distance=4.)
        self.assertEqual(self.act(),"chop")
        self.assertEqual(self.e.nav.lock,("log",-2,65,4))

    def test_clear_close_leaves_and_avoid_endless_holds(self):
        self.p["ray"]=dict(hit="block",type="leaves",distance=.44)
        self.assertEqual(self.act(),"mine_hold")
        self.assertEqual(self.act(),"mine_hold")
        self.assertNotEqual(self.act(),"mine_hold")
        self.e.reset(self.task)
        self.assertIsNone(self.e.leaf_face)
        self.s.update(pitch=60.)
        self.p["ray"]["distance"]=1.9
        self.assertNotIn(self.act(),("mine_hold","chop"))
        self.s.update(pitch=0.,wooden_pickaxe=1,wooden_sword=1)
        self.assertEqual(self.act(),"mine_hold")
        self.assertEqual(self.e.day_reason,"clear_view")

    def test_turn_to_nearby_foliage_in_a_narrow_gap(self):
        self.s.update(pitch=0., yaw=25.)
        self.put(0,1,1,"leaves")
        self.put(-1,1,1,"leaves")
        self.assertIn(self.act(),("turn_right","turn_left"))
        self.assertEqual(self.e.nav.note["replan"],"aim_leaves")

    def test_no_astar_on_open_land_or_one_high_step(self):
        with patch.object(Terrain,"route",side_effect=AssertionError("unneeded A*")):
            for kind in ("log","scout","animal","leaves"):
                n=Navigator()
                n.observe(self.s,self.p,None)
                self.assertEqual(n.plan(self.s,kind,(.5,65.,5.5),1.),"forward")
                self.put(0,0,1,"dirt")
                self.assertEqual(n.plan(self.s,kind,(.5,65.,5.5),1.),"forward_jump")
                self.assertEqual(n.note["mode"],"direct")
                self.put(0,0,1,"air")
            n.scout(self.s,self.p)

    def test_obstacle_needs_local_route(self):
        for block in ("water","lava","log","stone"):
            self.put(0,0,1,block)
            self.put(0,1,1,block)
            n=Navigator()
            n.observe(self.s,self.p,None)
            a=n.plan(self.s,"log",(.5,65.,5.5),1.)
            self.assertEqual(n.note["mode"],"local_astar")
            self.assertNotIn(a,(None,"forward","forward_jump"))
            self.assertNotIn((0,64,1),n.note["path"])
        self.put(0,1,1,"air")
        self.put(0,2,0,"stone")
        n=Navigator()
        n.observe(self.s,self.p,None)
        self.assertNotEqual(n.plan(self.s,"log",(.5,65.,5.5),1.),"forward_jump")
