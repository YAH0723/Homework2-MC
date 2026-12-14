"""Synthetic terrain fixtures, no map-specific rules in the teacher."""
import unittest

import numpy as np

from mc_rl.expert import Expert
from mc_rl.features import EpisodeMemory, snapshot
from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, GRID_MAX, GRID_MIN, grid_index, extract
from mc_rl.tasks import TaskTracker, get_task
from mc_rl.teacher_navigation import Terrain


class DayNavTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.ones(GRID_CELLS, dtype=np.int8)
        for x in range(GRID_MIN[0], GRID_MAX[0]+1):
            for z in range(GRID_MIN[2], GRID_MAX[2]+1):
                self.put(x,-1,z,"dirt")
        self.s = dict(snapshot({}), x=.5, y=64., z=.5, yaw=0., pitch=0., wooden_pickaxe=1, wooden_sword=1)
        self.priv = dict(grid=self.grid, entities=[], logs=[], grid_offset=(-.5,0,-.5))
        self.mem = EpisodeMemory()
        self.mem.observe(self.s)
        task = get_task("survive_day")
        self.t = TaskTracker(task)
        self.t.start(self.s, self.mem)
        self.e = Expert()
        self.e.reset(task)

    def put(self,x,y,z,kind):
        self.grid[grid_index(x,y,z)] = BLOCK_CODES[kind]

    def act(self, ticks=1100):
        self.s["ticks"] = self.mem.ticks = ticks
        return self.e.act(self.s, self.priv, self.mem, self.t)

    def plan_food(self, ticks=1100):
        # Exercise the route planner on a known synthetic map. Visibility
        # and occlusion at the public act() boundary are tested separately.
        self.s["ticks"] = self.mem.ticks = ticks
        self.e.nav.observe(self.s,self.priv,self.mem.last_macro)
        return self.e._day_food(self.s,self.priv)

    def test_walk_jump_drop_and_ceiling(self):
        self.put(0,0,1,"dirt")
        t = Terrain(self.s,self.grid)
        self.assertEqual(t.route((.5,65,1.5),.1,{}),[(0,65,1)])
        self.put(0,2,0,"stone")
        self.assertNotIn((0,65,1),dict(t.neighbors(t.start)))
        self.put(0,2,0,"air")
        for y in (-1,-2,-3):
            self.put(1,y,0,"air")
        self.assertFalse(any(v[0]==1 for v,_ in t.neighbors(t.start)))
        self.put(1,-3,0,"stone")
        self.assertIn((1,62,0),dict(t.neighbors(t.start)))
        self.put(1,0,0,"water")
        self.assertFalse(any(v[0]==1 for v,_ in t.neighbors(t.start)))

    def test_tree_with_pig_behind_and_persistent_detour(self):
        for y in range(4):
            self.put(0,y,1,"log")
        self.priv.update(ray=dict(hit="block",type="log",distance=.3),
                         entities=[dict(name="Pig",dx=0,dy=0,dz=6)])
        action = self.plan_food()
        route = self.e.nav.note["path"]
        self.assertEqual(action,"strafe_right" if route[0][0] < 0 else "strafe_left")
        self.assertFalse(any(a==0 and b==1 for a,_,b in route))
        self.assertGreaterEqual(len(route), 6)
        self.s["yaw"] = 90 if route[0][0] < 0 else -90
        self.assertEqual(self.plan_food(1108), "forward")
        self.assertEqual(self.e.nav.note["entity"], "Pig")
        self.priv["entities"].append(dict(name="Cow",dx=-3,dy=0,dz=0))
        self.plan_food(1116)
        self.assertEqual(self.e.nav.note["entity"],"Pig")

    def test_offscreen_animal_does_not_undo_detour(self):
        # Reproduce the left/right flip: a tree forces a side approach and
        # neither flank has two clear cells to strafe through.
        for x,z in ((0,1),(-2,0),(2,0)):
            for y in range(3):
                self.put(x,y,z,"log")
        self.priv.update(entities=[dict(name="Cow",dx=0,dy=0,dz=6)])
        self.e.mem = self.mem
        a = self.plan_food()
        self.assertIn(a,("turn_left_big","turn_right_big"))
        self.priv["entities"] = []
        self.s["yaw"] = 60 if "right" in a else -60
        for i in range(1,4):
            self.mem.ticks = self.s["ticks"] = 1100+8*i
            self.e.nav.observe(self.s,self.priv,a)
            a = self.e._day_resources(self.s,self.priv,self.t)
            self.assertEqual(self.e.day_reason,"finish_detour")
            if a == "forward":
                break
            self.assertEqual(a,"turn_right" if self.s["yaw"]>0 else "turn_left")
            self.s["yaw"] += 15 if "right" in a else -15
        self.assertEqual(a,"forward")
        self.assertIsNone(self.e.prey_step)

    def test_flat_diagonal_and_curve_do_not_cross_water_or_gap(self):
        n = self.e.nav
        n.observe(self.s,self.priv,None)
        from mc_rl.macros import WALK_TURNS
        self.assertEqual(n.plan(self.s,"scout",(3.5,64,3.5),.1),
                         "walk_turn_left" if WALK_TURNS else "forward_left")
        self.assertTrue(n._lane(self.s,0,-30))
        for block in ("water","air","lava"):
            self.put(0,-1,1,block)
            self.assertIsNone(n._lane(self.s,0,-30))
            self.assertIsNone(n._lane(self.s,-45))
        self.put(0,-1,1,"dirt")
        self.put(1,1,1,"log")
        self.assertIsNone(n._lane(self.s,0,-30))

    def test_aimed_tree_miss_does_not_realign_to_grid(self):
        self.s.update(x=.10,z=.40,yaw=-15.,pitch=30.)
        self.put(0,0,2,"log")
        self.priv.update(logs=[(.4,.5,2.1)],ray=dict(type="air",distance=1.2))
        n = self.e.nav
        n.observe(self.s,self.priv,"turn_left")
        self.assertEqual(self.e._day_block(self.s,self.priv,"log",None),"forward")
        self.assertEqual(n.note["steer"],"close_in")
        self.put(0,-1,1,"water")
        n.observe(self.s,self.priv,"turn_left")
        self.assertNotEqual(self.e._day_block(self.s,self.priv,"log",None),"forward")

    def test_no_countersteer_on_open_lane_or_drifting_camera(self):
        n = self.e.nav
        self.s.update(yaw=105.,pitch=24.)
        n.observe(self.s,self.priv,"walk_turn_right")
        self.assertEqual(n.plan(self.s,"scout",(-4.5,64,.5),.6),"forward")
        self.s["pitch"] = 39.
        self.assertEqual(n.scout(self.s,self.priv),"look_up")
        self.s["pitch"] = 24.
        for m in ("turn_left","turn_right")*2:
            n.observe(self.s,self.priv,m)
        self.assertEqual(n.note.get("replan"),"yaw_conflict")
        self.assertFalse(n.failed)

    def test_bend_uses_next_landing_and_rejects_water(self):
        # Slight momentum has taken the player past a one-block turn.
        n = self.e.nav
        self.s.update(x=.30,z=.236,yaw=135.)
        n.observe(self.s,self.priv,"turn_right")
        path = [(0,64,-1),(-1,64,-1),(-2,65,-1)]
        self.put(-1,0,0,"dirt")
        self.assertEqual(n._bend(self.s,path),"forward")
        self.put(-1,0,0,"water")
        self.assertIsNone(n._bend(self.s,path))
        self.put(-1,0,0,"air")
        self.put(-1,-1,0,"air")
        self.assertIsNone(n._bend(self.s,path))

    def test_scout_prefers_open_route_over_shorter_detour(self):
        n = self.e.nav
        n.observe(self.s,self.priv,None)
        for z in (1,2,3):
            self.put(0,0,z,"water")
        open_lane=(4.5,64,.5)
        goal=n._scout_goal(self.s,[(0,(.5,64,4.5)),(.1,open_lane)])
        self.assertEqual(goal,open_lane)

    def test_switch_to_clearly_nearer_visible_tree(self):
        self.s.update(wooden_pickaxe=0, wooden_sword=0)
        self.s["pitch"] = 20
        self.put(0,1,4,"log")
        self.put(2,1,5,"log")
        self.act()
        key = self.e.nav.lock
        self.assertEqual(key, ("log",0,65,4))
        self.put(-1,1,2,"log")
        self.act(1108)
        self.assertEqual(self.e.nav.lock,("log",-1,65,2))
        self.assertEqual(self.e.nav.note["release"],"nearer_log")
        self.put(0,1,2,"log")
        self.act(1116)
        self.assertEqual(self.e.nav.lock,("log",-1,65,2))  # gap < .6
        self.put(-1,1,2,"air")
        self.act(1124)
        self.assertEqual(self.e.nav.lock,("log",0,65,2))
        self.e.reset(get_task("survive_day"))
        self.assertIsNone(self.e.nav.lock)
        self.assertFalse(self.e.nav.visited)

    def test_failed_edge_survives_camera_rotation(self):
        self.priv["entities"] = [dict(name="Cow",dx=0,dy=0,dz=7)]
        self.assertEqual(self.plan_food(),"forward")
        edge = self.e.nav.edge
        self.mem.last_macro = "forward"
        self.s["stuck"] = 1
        self.assertIn(self.plan_food(1108), ("turn_left_big","turn_right_big"))
        self.assertIn(edge,self.e.nav.failed)
        self.mem.last_macro = "turn_left_big"
        self.s["stuck"] = 0
        self.plan_food(1116)
        self.assertIn(edge,self.e.nav.failed)
        self.assertNotEqual(edge,self.e.nav.edge)

    def test_unmet_needs_after_timeout_and_opportunistic_loot(self):
        self.s.update(food=16, torch=0, meat=0, stick=1,pitch=25)
        self.e.day_coal_since = 3040
        self.e.day_site_checks = 4
        self.assertNotEqual(self.act(7072), "sneak")
        self.assertGreater(self.e.nav.note["length"],0)
        self.priv["entities"] = [dict(name="beef",dx=0,dy=0,dz=2)]
        self.assertEqual(self.act(7800),"forward")
        self.assertEqual(self.e.nav.note["kind"],"pickup")
        self.s.update(beef=1,meat=1)
        self.assertEqual(self.act(7816),"equip_meat")
        self.s.update(hand="beef")
        self.assertEqual(self.act(7824),"eat")
        self.s.update(beef=0,meat=0,hand="air",food=19,coal=1)
        self.assertEqual(self.act(7900),"craft_torch")
        self.s["pitch"] = 85
        self.assertIn(self.act(10504),("dig_down","equip_pickaxe"))
        self.assertEqual(self.e.day_stage,"shelter")

    def test_grid_avoids_lava_and_drop_on_shortest_route(self):
        self.put(0,0,1,"lava")
        self.put(-1,-1,0,"water")
        self.put(1,1,0,"log")
        t = Terrain(self.s,self.grid)
        self.assertEqual(list(dict(t.neighbors(t.start))),[(0,64,-1)])
        path = t.route((.5,64,4.5),.3,{})
        self.assertEqual(path[0],(0,64,-1))
        self.assertEqual(path[-1],(0,64,4))

    def test_coal_is_always_the_search_goal_even_with_no_food(self):
        self.s.update(meat=0,food=12,pitch=25)
        for tick in (600,1240,1880,2520,3900,6900):
            self.act(tick)
            self.assertEqual(self.e.focus,"coal")
            self.assertEqual(self.e.day_reason,"scout_surface")
            self.assertIn("coal_heading",self.e.nav.note)
        self.s.update(torch=4,log=5)
        self.act(7200)
        self.assertEqual(self.e.day_reason,"survey_terrain")
        self.assertIsNone(self.e.focus)

    def test_roadside_encounter_resumes_bearing_after_pickup(self):
        self.s.update(meat=2,food=20,pitch=25)
        self.act(1000)
        bearing=self.e.nav.coal.heading
        self.priv["entities"]=[dict(name="Sheep",dx=0,dy=0,dz=3)]
        self.act(1008)
        self.assertEqual(self.e.day_stage,"food")
        self.assertEqual(self.e.focus,"food")
        self.priv.update(ray=dict(hit="entity",type="Sheep",distance=2.))
        self.assertEqual(self.act(1016),"equip_sword")
        self.s.update(hand="wooden_sword")
        self.assertEqual(self.act(1024),"attack")
        self.mem.last_macro = "attack"
        self.s.update(yaw=90,pitch=30)
        self.priv.update(ray=None,entities=[dict(name="mutton",dx=-1,dy=0,dz=0)])
        self.assertEqual(self.act(1176),"forward")
        self.assertEqual(self.e.nav.note["kind"],"pickup")
        self.priv["entities"]=[dict(name="Cow",dx=-3,dy=0,dz=0)]
        self.t.prev = self.s.copy()
        self.s.update(meat=4,mutton=2)
        self.act(1184)
        self.assertEqual(self.e.day_reason,"scout_surface")
        self.assertEqual(self.e.nav.note["coal_heading"],bearing)
        self.assertIsNone(self.e.nav.roam)
        self.assertNotIn("coal_redirect",self.e.nav.note)
        self.assertIsNone(self.e.last_prey)

    def test_short_loss_keeps_the_last_visible_target(self):
        self.s.update(food=20,meat=0,pitch=25)
        self.priv["entities"]=[dict(name="Cow",dx=0,dy=0,dz=4)]
        self.act(900)
        self.assertEqual(self.e.day_stage,"food")
        self.s["yaw"]=120
        self.priv["entities"]=[]
        self.act(908)
        self.assertEqual(self.e.day_reason,"check_last_sighting")
        self.act(916)
        self.assertEqual(self.e.day_stage,"food")
        self.assertEqual(self.e.last_prey[1],"Cow")
        self.assertEqual(self.e.nav.coal.resume_heading,0)

    def test_no_timer_abandons_prey_but_shelter_still_preempts(self):
        self.s.update(meat=0,pitch=20)
        self.priv["entities"]=[dict(name="Pig",dx=0,dy=0,dz=2)]
        self.act(1000)
        self.assertEqual(self.e.day_stage,"food")
        for tick in (1640,1648):
            self.act(tick)
            self.assertEqual(self.e.day_stage,"food")
        self.act(1800)
        self.assertEqual(self.e.day_stage,"food")
        self.s["pitch"]=85
        self.act(10000)
        self.assertEqual(self.e.day_stage,"shelter")
        self.e.reset(get_task("survive_day"))
        self.assertIsNone(self.e.last_prey)
        self.assertIsNone(self.e.nav.coal.heading)

    def test_symbolic_day_never_calls_empty_hunt(self):
        from unittest.mock import patch
        self.s.update(food=20,meat=0,pitch=15)
        self.priv={}
        with patch.object(self.e,"hunt",side_effect=AssertionError("empty patrol")):
            self.act(1000)
            self.assertEqual(self.e.day_reason,"scout_surface")
            self.priv["entities"]=[dict(name="Pig",dx=0,dy=0,dz=-2)]
            self.act(1008)
            self.assertEqual(self.e.day_stage,"coal")
        self.priv.update(ray=dict(hit="entity",type="Cow",distance=2.))
        self.assertEqual(self.act(1016),"equip_sword")
        self.s.update(hand="wooden_sword")
        self.assertEqual(self.act(1024),"attack")
        self.mem.last_macro="attack"
        self.priv={}
        self.act(1040)
        self.assertEqual(self.e.day_stage,"food")
        self.s.update(beef=1,meat=1)
        self.act(1048)
        self.assertEqual(self.e.day_reason,"scout_surface")

    def test_full_supplies_do_not_idle_or_start_shaft_before_dusk(self):
        self.s.update(food=20, meat=2, torch=4, log=0)
        self.s["pitch"] = 25
        self.put(0,1,4,"log")
        self.act(2700)
        self.assertEqual(self.e.day_reason,"nearby_reserve")
        self.s.update(log=4, meat=4)
        self.put(0,1,4,"air")
        self.assertIn(self.act(4500),("forward","sprint_jump"))
        self.assertEqual(self.e.day_reason,"survey_terrain")
        self.assertIsNone(self.e.shaft_anchor)
        self.assertEqual(self.act(10000), "look_down")
        self.s["pitch"]=85
        self.assertEqual(self.act(10032), "dig_down")
        self.assertEqual(self.e.day_stage,"shelter")

    def test_no_false_stall_from_crafting_or_shelter_wait(self):
        self.s["pitch"] = 25
        self.act()
        n = self.e.nav
        self.assertIsNotNone(n.goal)
        for a in ["craft_table"] + ["sneak"] * 30:
            n.observe(self.s, self.priv, a)
            self.assertNotIn("replan", n.note)
        self.assertFalse(n.avoid)

    def test_failed_placement_only_clears_confirmed_leaves(self):
        self.s.update(wooden_pickaxe=0,wooden_sword=0,crafting_table=1,planks=5,stick=4,hand="air")
        self.mem.last_macro = "place_table"
        self.priv["ray"] = dict(hit="block",type="leaves",distance=1.3)
        self.assertEqual(self.act(),"chop")
        self.priv["ray"]["type"] = "crafting_table"
        self.assertNotEqual(self.act(),"chop")

    def test_food_corner_does_not_overshoot_one_cell_turn(self):
        # A two-cell approach to a drop blocked on one side by a tree.
        self.put(0,0,1,"log")
        self.put(0,1,1,"log")
        self.s.update(yaw=90.)
        self.priv["entities"] = [dict(name="beef",dx=-1,dy=0,dz=1.7)]
        self.assertEqual(self.plan_food(),"forward_left")
        self.assertTrue(self.e.nav.note["corner"])
        self.put(0,0,1,"water")
        self.assertEqual(self.plan_food(1116),"forward")
        self.put(0,0,1,"log")
        self.s.update(yaw=-90.)
        self.priv["entities"][0]["dx"] = 1
        self.assertEqual(self.plan_food(1124),"forward_right")

    def test_oscillating_approach_despite_nonzero_displacement(self):
        from mc_rl.teacher_navigation import Navigator
        n = Navigator()
        for i in range(5):
            sign = 1 if i % 2 else -1
            self.s.update(x=.5+sign, yaw=90*sign, ticks=200+i*32, stuck=0)
            n.observe(self.s,self.priv,None if i==0 else "forward")
            n.plan(self.s,"pickup",(.5,64,1.5),.8)
        self.s.update(x=1.5, ticks=360)
        n.observe(self.s,self.priv,"forward")
        self.assertEqual(n.note["replan"],"route_cycle")
        self.assertIsNone(n.plan(self.s,"pickup",(.5,64,1.5),.8))
        self.assertIsNotNone(n.plan(self.s,"scout",(4.5,64,.5),.8))
        self.s["ticks"] = 688
        n.observe(self.s,self.priv,None)
        self.assertIsNotNone(n.plan(self.s,"pickup",(.5,64,1.5),.8))

    def test_coal_drop_is_privileged_and_overrides_search(self):
        from mc_rl.privileged import ENTITY_CODES
        self.s["pitch"] = 25
        self.priv = extract(dict(priv_grid=self.grid,priv_entities=[[ENTITY_CODES["coal"],0,0,2,1]]))
        self.assertEqual(self.act(),"forward")
        self.assertEqual(self.e.day_reason,"collect_coal")
