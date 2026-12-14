"""Regression fixtures for daytime hunting, no world or seed lookup."""
import unittest
import numpy as np
from mc_rl.expert import Expert
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, grid_index
from mc_rl.tasks import TaskTracker, get_task


class HuntLockTest(unittest.TestCase):
    def setUp(self):
        self.grid = np.ones(GRID_CELLS, dtype=np.int8)
        for x in range(-10,11):
            for z in range(-10,11):
                self.grid[grid_index(x,-1,z)] = BLOCK_CODES["dirt"]
        self.s = dict(snapshot({}),x=.5,y=64.,z=.5,yaw=0.,pitch=15.,ticks=0,
                      wooden_sword=1,wooden_pickaxe=1,food=20,meat=0,hand="wooden_sword")
        self.e=Expert()
        self.m=EpisodeMemory()
        self.m.observe(self.s)
        task=get_task("survive_day")
        self.e.reset(task)
        self.t=TaskTracker(task)
        self.t.start(self.s.copy(),self.m)
        self.cow=dict(name="Cow",dx=0.,dy=0.,dz=2.)

    def act(self,t,*entities,ray=None):
        self.s["ticks"]=self.m.ticks=t
        raw=dict(grid=self.grid,entities=entities,ray=ray)
        a=self.e.act(self.s,raw,self.m,self.t)
        self.m.last_macro=a
        return a

    def test_downhill_knockback_does_not_level_camera(self):
        # Relative geometry observed after a hit from above a slope.
        self.s.update(yaw=330.,pitch=45.,x=.24,z=.56)
        for x in range(4):
            for z in range(4):
                if x or z:
                    self.grid[grid_index(x,-1,z)]=BLOCK_CODES["air"]
                    self.grid[grid_index(x,-2 if max(x,z)==1 else -3,z)]=BLOCK_CODES["dirt"]
        near=dict(self.cow,dx=.71,dy=-1.,dz=1.08)
        hit=dict(hit="entity",type="Cow",distance=1.73)
        self.assertEqual(self.act(1000,near,ray=hit),"attack")
        lower=dict(self.cow,dx=1.79,dy=-1.96,dz=1.99)
        self.assertNotEqual(self.act(1016,lower),"look_level")
        self.assertEqual(self.e.last_prey[0],1016)
        self.assertEqual(self.e.day_stage,"food")
        self.s.update(yaw=315.,pitch=0.)
        self.assertEqual(self.act(1024),"look_down")
        self.assertEqual(self.act(1032),"look_down")
        self.assertEqual(self.e.day_stage,"food")
        self.s.update(pitch=45.)
        self.assertEqual(self.act(1040,near,ray=hit),"attack")

    def test_same_species_nearest_last_position_wins_over_closer_bystanders(self):
        self.act(1000,dict(self.cow,dx=1.,dz=4.))
        target=dict(self.cow,dx=1.1,dz=4.25)
        self.act(1008,self.cow,dict(self.cow,name="Pig"),target,
                 ray=dict(hit="entity",type="Pig",distance=2.))
        self.assertEqual(self.e.last_prey,(1008,"Cow",(1.6,64.,4.75)))
        self.assertNotEqual(self.m.last_macro,"attack")
        self.act(1016,dict(self.cow,name="Pig",dz=1.6))
        self.assertEqual(self.e.last_prey,(1008,"Cow",(1.6,64.,4.75)))
        self.assertEqual(self.e.day_stage,"food")

    def test_existing_loose_beef_cannot_finish_a_live_cow_encounter(self):
        self.act(1000,self.cow)
        self.act(1008,self.cow,dict(self.cow,name="beef",dz=1.5))
        self.assertEqual(self.e.last_prey[1],"Cow")
        self.s.update(meat=1,beef=1)
        self.act(1016,self.cow)
        self.assertEqual(self.e.day_stage,"food")
        self.assertNotIn("hunt_collected",self.e.nav.note)

    def test_only_new_matching_meat_releases_lock(self):
        self.s.update(meat=1,beef=1)
        self.act(1000)
        self.act(1008,self.cow,ray=dict(hit="entity",type="Cow",distance=2.))
        self.s.update(porkchop=1,meat=2)
        self.act(1016,dict(self.cow,name="porkchop"))
        self.assertEqual(self.e.day_stage,"food")
        self.s.update(pitch=35.)
        self.act(1024,dict(self.cow,name="beef"),dict(self.cow,name="Pig"))
        self.assertEqual(self.e.nav.note["kind"],"pickup")
        self.act(1032)
        self.assertEqual(self.e.day_stage,"food")
        self.s.update(meat=3,beef=2)
        self.act(1040,self.cow)
        self.assertEqual(self.e.day_reason,"scout_surface")
        self.assertEqual(self.e.nav.note["coal_heading"],0)
        self.assertIsNone(self.e.last_prey)

    def test_visible_prey_interrupts_ore_and_lock_survives_unrelated_ore(self):
        self.grid[grid_index(0,1,3)] = BLOCK_CODES["coal_ore"]
        ray=dict(hit="block",type="coal_ore",distance=2.6)
        self.act(1000,dict(self.cow,dx=1.),ray=ray)
        self.assertEqual(self.e.day_stage,"food")
        self.act(1016,ray=ray)
        self.assertEqual(self.e.day_stage,"food")
        self.s.update(life=7,pitch=85.)
        self.act(1024)
        self.assertEqual(self.e.day_stage,"shelter")
