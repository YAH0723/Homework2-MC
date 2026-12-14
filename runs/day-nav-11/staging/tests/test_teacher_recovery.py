"""Targeted regression cases for the all-day teacher. No Minecraft launch."""
import unittest
from unittest.mock import patch
import numpy as np
from mc_rl.expert import Expert
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, grid_index
from mc_rl.tasks import get_task, TaskTracker
from mc_rl.teacher_navigation import Terrain


class DayRecovery(unittest.TestCase):
    def setUp(self):
        self.g = np.ones(GRID_CELLS, dtype=np.int8)
        for x in range(-10,11):
            for z in range(-10,11):
                self.put(x,-1,z,"dirt")
        self.s = dict(snapshot({}),x=.5,y=64.,z=.5,pitch=0.,yaw=0.,ticks=0.,
                      wooden_sword=1,wooden_pickaxe=1,food=20,meat=3)
        self.raw = dict(grid=self.g,entities=[],ray=None)
        self.e = Expert()
        self.task = get_task("survive_day")
        self.e.reset(self.task)
        self.m = EpisodeMemory()
        self.m.observe(self.s)
        self.t = TaskTracker(self.task)
        self.t.start(self.s,self.m)

    def put(self,x,y,z,kind):
        self.g[grid_index(x,y,z)]=BLOCK_CODES[kind]

    def act(self,tick):
        self.s["ticks"]=self.m.ticks=tick
        a=self.e.act(self.s,self.raw,self.m,self.t)
        self.m.last_macro=a
        return a

    def test_aim_at_trunk_edge_through_gap(self):
        self.s.update(wooden_sword=0,wooden_pickaxe=0,yaw=0.)
        self.put(0,1,2,"leaves")
        self.put(-1,1,4,"log")
        self.raw["ray"]=dict(hit="block",type="leaves",distance=1.5)
        self.assertIn(self.act(40),("fine_right","turn_right"))
        # Visible patch is on the right of the occluded centre.
        self.assertGreater(self.e.nav.note["aim_angles"][0],14.04)
        self.assertNotIn("clear_leaf",self.e.nav.note)

    def test_thin_trunk_between_two_reachable_camera_angles(self):
        self.s.update(yaw=-90.,pitch=10.,wooden_pickaxe=0,wooden_sword=0)
        p=dict(logs=[(3.,.5,0.)],ray=dict(hit="block",type="leaves",distance=3.49),
               log_aim={(3,64,0):(-90.,13.2)})
        self.e.mem=self.m
        self.e.nav.observe(self.s,self.raw,None)
        self.assertEqual(self.e._day_block(self.s,p,"log",None),"fine_down")
        self.m.last_macro="fine_down"
        self.s.update(pitch=15.)
        p["log_aim"][(3,64,0)]=(-90.,11.8)
        p["ray"]["distance"]=2.396
        self.assertEqual(self.e._day_block(self.s,p,"log",None),"mine_hold")
        self.assertEqual(self.e.nav.note["replan"],"clear_aim_gap")
        self.m.last_macro="mine_hold"
        p["ray"]=dict(hit="block",type="log",distance=2.52)
        self.assertEqual(self.e._day_block(self.s,p,"log",None),"chop")
        self.assertFalse(self.e.trunk_views)

    def test_near_sheep_aim_before_corner_and_require_real_hit(self):
        self.s.update(meat=0,pitch=23.66,yaw=215.,hand="wooden_sword")
        self.raw["entities"]=[dict(name="Sheep",dx=2.03,dy=-1.5,dz=-1.8)]
        for x in range(0,5):
            for z in range(-5,0):
                self.put(x,-1,z,"air")
        with patch.object(Terrain,"route",side_effect=AssertionError("detour before aiming")):
            self.assertEqual(self.act(3616),"turn_right")
            self.assertEqual(self.e.nav.note["replan"],"aim_animal")
            self.s.update(yaw=230.)
            self.assertEqual(self.act(3624),"look_down")
            self.raw["ray"]=dict(hit="entity",type="Sheep",distance=2.16)
            self.assertEqual(self.act(3632),"attack")

    def wall(self):
        for x in range(-2,3):
            for y in range(0,3):
                self.put(x,y,3,"stone")
        self.raw["ray"]=dict(hit="block",type="stone",distance=2.5)
        self.e.day_coal_since=1000

    def test_only_exposed_large_faces_then_prioritize_new_ore(self):
        self.wall()
        self.put(0,1,4,"coal_ore")
        self.assertEqual(self.act(1600),"equip_pickaxe")
        self.assertEqual(self.e.sight.audit["coal"],0)
        self.assertEqual(self.e.day_reason,"probe_stone")
        self.s["hand"]="wooden_pickaxe"
        self.assertEqual(self.act(1608),"mine_hold")
        self.put(0,1,3,"air")
        self.raw["ray"]=dict(hit="block",type="coal_ore",distance=3.5)
        self.assertEqual(self.act(1616),"chop")
        self.assertEqual(self.e.day_reason,"exposed_ore")

    def test_trial_limits_and_safety(self):
        self.wall()
        self.s["hand"]="wooden_pickaxe"
        self.assertNotEqual(self.act(1100),"mine_hold")
        self.assertEqual([self.act(t) for t in range(1304,1344,8)],["mine_hold"]*5)
        self.assertNotEqual(self.act(1344),"mine_hold")
        self.e.stone_target=None
        self.e.stone_trials={(0,65,3),(1,65,3),(-1,65,3)}
        self.act(1520)
        self.assertNotEqual(self.e.day_reason,"probe_stone")
        self.e.stone_trials.clear()
        self.put(0,0,1,"water")
        self.s["pitch"]=28
        self.act(1600)
        self.assertNotEqual(self.e.day_reason,"probe_stone")
        self.put(0,0,1,"air")
        self.s["pitch"]=0
        self.act(10000)
        self.assertNotEqual(self.e.day_reason,"probe_stone")

    def test_small_patch_and_floor_are_not_exploratory_targets(self):
        self.e.day_coal_since=0
        for x in range(-3,4):
            for z in range(1,5):
                self.put(x,-1,z,"stone")
        self.s["pitch"]=30.
        self.put(0,1,3,"stone")
        self.act(2000)
        self.assertNotEqual(self.e.day_reason,"probe_stone")

    def test_water_stall_without_bank_visibility(self):
        self.put(0,0,0,"water")
        self.put(0,1,1,"stone")
        self.raw["ray"]=dict(hit="block",type="stone",distance=.33)
        self.s.update(stuck=4)
        self.m.last_macro="forward_jump"
        self.e.water_escape=True
        self.e.escape_heading=0.
        self.e.bank=(.5,65.,2.5)
        self.assertEqual(self.act(11528),"turn_right_big")
        self.assertIn((.5,65.,2.5),self.e.bank_avoid)
        self.assertIsNone(self.e.bank)
        self.s.update(yaw=60.,stuck=0)
        self.raw["ray"]=None
        self.assertEqual(self.act(11536),"turn_left")
        self.assertEqual(self.e.bank,(-.5,64.,1.5))
        self.assertEqual(self.e.nav.note["replan"],"new_water_lane")
        self.s["yaw"]=45.
        self.assertEqual(self.act(11544),"forward_jump")
        self.assertIsNone(self.e.water_scan)
        self.put(0,0,0,"air")
        self.act(11552)
        self.act(11560)
        self.assertFalse(self.e.water_escape)
        self.assertEqual(self.e.water_leg_until,0)

    def test_enclosed_scan_bounded_even_with_no_new_bank(self):
        self.put(0,0,0,"water")
        self.s["stuck"]=3
        self.raw["ray"]=dict(hit="block",type="stone",distance=.33)
        for x in range(-1,2):
            for z in range(-1,2):
                if x or z:
                    self.put(x,1,z,"stone")
        moves=[]
        for i in range(12):
            a=self.act(1200+i*8)
            moves.append(a)
            self.s["stuck"]=0
            self.s["yaw"]+={"turn_right_big":60,"turn_left_big":-60}.get(a,0)
            if a=="forward_jump":
                break
        self.assertEqual(moves[0],"turn_right_big")
        self.assertIn("forward_jump",moves)
        self.e.reset(self.task)
        self.assertFalse(self.e.bank_avoid)
        self.assertIsNone(self.e.water_scan)
        self.assertFalse(self.e.stone_trials)
