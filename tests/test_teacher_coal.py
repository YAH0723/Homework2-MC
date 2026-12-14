"""Coal scouting must leave a loop while respecting local visibility and safety."""
import math
import unittest

import numpy as np

from mc_rl.expert import Expert
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, grid_index
from mc_rl.tasks import TaskTracker, get_task
from mc_rl.teacher_navigation import CoalSearch, Navigator


class CoalSearchTests(unittest.TestCase):
    def test_wide_loop_across_different_cells(self):
        search = CoalSearch()
        points = [(x,0) for x in range(13)]+[(12,z) for z in range(1,9)]
        points += [(x,8) for x in range(11,-1,-1)]+[(0,z) for z in range(7,0,-1)]
        self.assertEqual(len(points),len(set(points)))
        for i,(x,z) in enumerate(points):
            why=search.update(dict(x=x,z=z,ticks=i*8,yaw=-90.))
            if why:
                break
        self.assertEqual(why,"coal_loop")
        self.assertNotEqual(search.heading,270.)
        self.assertGreater(search.turn_until,i*8)

    def test_straight_road_and_detour_keep_the_bearing(self):
        search=CoalSearch()
        for i in range(220):
            x=3 if 14<=i<=20 else 0
            s=dict(x=x,z=i,yaw=0 if not x else 90,ticks=i*8)
            self.assertIsNone(search.update(s))
        self.assertEqual(search.heading,0)
        self.assertGreater(search.cost(s,(.5,0,214)),search.cost(s,(.5,0,225)))
        self.assertGreater(len(search.areas),20)

    def test_stationary_and_resumed_exploration(self):
        search=CoalSearch()
        for j in range(25):
            why=search.update(dict(x=0,z=0,yaw=0,ticks=j*8))
        self.assertEqual(why,"coal_blocked")
        self.assertIsNone(search.update(dict(x=2,z=4,yaw=95,ticks=900)))
        self.assertEqual(search.heading,95)
        self.assertEqual(search.track[0][0],0)

    def setUp(self):
        self.grid=np.ones(GRID_CELLS,dtype=np.int8)
        for x in range(-10,11):
            for z in range(-10,11):
                self.grid[grid_index(x,-1,z)]=BLOCK_CODES["dirt"]
        self.raw=dict(grid=self.grid,entities=[],ray=None)
        self.s=dict(snapshot({}),x=.5,y=64.,z=.5,yaw=0.,pitch=15.,ticks=0.,
                    wooden_sword=1,wooden_pickaxe=1,food=20,meat=2,stick=1)
        self.e=Expert()
        self.task=get_task("survive_day")
        self.e.reset(self.task)
        self.m=EpisodeMemory()
        self.m.observe(self.s)
        self.t=TaskTracker(self.task)
        self.t.start(self.s,self.m)
        self.e.day_coal_since=300

    def act(self,tick):
        self.m.ticks=self.s["ticks"]=tick
        move=self.e.act(self.s,self.raw,self.m,self.t)
        self.m.last_macro=move
        return move

    def wall(self,distance):
        for x in range(-2,3):
            for y in range(3):
                self.grid[grid_index(x,y,distance)]=BLOCK_CODES["stone"]

    def test_approach_then_probe_visible_wall(self):
        self.wall(5)
        self.assertEqual(self.act(600),"forward")
        self.assertEqual(self.e.day_reason,"approach_stone")
        self.assertEqual(len(self.e.stone_trials),0)
        self.wall(3)
        self.s.update(z=2.5,pitch=0.)
        self.raw["ray"]=dict(hit="block",type="stone",distance=2.5)
        self.assertEqual(self.act(608),"equip_pickaxe")
        self.assertEqual(self.e.day_reason,"probe_stone")
        self.s["hand"]="wooden_pickaxe"
        self.assertEqual(self.act(616),"mine_hold")

    def test_prompt_coal_takes_priority_over_leaf_and_search_bearing(self):
        self.grid[grid_index(1,1,3)]=BLOCK_CODES["coal_ore"]
        self.raw["ray"]=dict(hit="block",type="leaves",distance=1.)
        self.act(1000)
        self.assertEqual(self.e.day_reason,"exposed_ore")

    def test_unseen_wall_never_changes_focus(self):
        self.wall(-5)
        self.act(1000)
        self.assertEqual(self.e.day_reason,"scout_surface")
        self.assertIsNone(self.e.wall_approach)
        self.assertIn("coal_heading",self.e.nav.note)
        self.e.reset(self.task)
        self.assertFalse(self.e.nav.coal.areas)

    def test_water_barrier_not_overridden_by_rock_or_bearing(self):
        self.wall(5)
        for x in range(-10,11):
            self.grid[grid_index(x,-1,1)]=BLOCK_CODES["water"]
        self.s["pitch"]=30.
        self.assertNotIn(self.act(1200),("forward","forward_jump","sprint_jump"))
        self.assertNotEqual(self.e.day_reason,"probe_stone")

    def test_non_coal_scout_does_not_record_search_area(self):
        n=Navigator()
        n.observe(self.s,self.raw,None)
        n.scout(self.s,self.raw)
        self.assertFalse(n.coal.areas)
        self.assertNotIn("coal_heading",n.note)
