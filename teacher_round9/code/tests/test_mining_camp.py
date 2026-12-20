import unittest
from mc_rl.mining_camp import MiningCamp,add
from mc_rl.features import snapshot

class MiningCampTests(unittest.TestCase):
    def setUp(self):
        self.c=MiningCamp()
        self.s=dict(snapshot({}),x=.5,y=70.,z=.5,yaw=0.,pitch=0.,ticks=0.,hand='wooden_pickaxe',wooden_pickaxe=1)
        self.c.initialize(self.s)

    def test_light_follows_excavated_path_not_walls(self):
        self.c.open={(0,70,0),(0,69,1),(0,68,2),(0,67,3),(0,66,4)}
        self.c.torches={(0,70,0)}
        self.assertEqual(self.c.light((0,68,2)),10)
        self.assertEqual(self.c.light((0,66,4)),6)
        self.assertEqual(self.c.light((1,70,0)),0)

    def test_place_torch_before_entering_dim_stair(self):
        self.c.open={(0,70,0),(0,69,1),(0,68,2)};self.c.torches={(0,70,0)}
        self.s.update(y=68.,z=2.5,torch=8)
        self.assertEqual(self.c.illuminate(self.s,(0,67,3)),'place_torch')
        self.assertEqual(self.c.pending_torch[0],(0,68,2))

    def test_no_torches_means_return_not_blind_mining(self):
        self.c.phase='lit_stairs';self.s['torch']=0
        self.assertEqual(self.c.illuminate(self.s,(0,69,1)),'sneak')
        self.assertEqual(self.c.phase,'safe_exit')

    def test_never_digs_below_own_feet(self):
        self.assertEqual(self.c.clear(self.s,{'observed':{(0,69,0):5}},(0,69,0)),'sneak')
        self.assertEqual(self.c.failure,'refuse_vertical_dig')

    def test_unseen_target_never_authorizes_swing(self):
        for _ in range(8):self.assertNotEqual(self.c.clear(self.s,{'observed':{}},(0,70,2)),'mine_hold')

    def test_visible_fluid_stops_excavation(self):
        p={'observed':{(0,70,1):5,(1,70,1):8}}
        self.assertEqual(self.c.clear(self.s,p,(0,70,1)),'sneak')
        self.assertEqual(self.c.failure,'visible_fluid')

    def test_waypoints_require_actual_excavation(self):
        self.assertEqual(self.c.walk(self.s,(0,69,1)),'sneak')
        self.assertEqual(self.c.failure,'unconfirmed_walk')

    def test_room_blueprint_does_not_destroy_return_stair(self):
        self.c.path=[(0,70,0),(0,69,1),(0,68,2)]
        self.c.room_step(self.s,{'observed':{}})
        self.assertEqual(len(self.c.room),9)
        self.assertFalse(self.c.room.intersection(self.c.path))
        self.assertEqual(self.c.home,(3,68,3))
        self.assertEqual(self.c.connector,(1,68,2))
        self.assertNotIn((1,68,3),self.c.room)

    def test_fractional_y_waits_before_digging(self):
        self.s['y']=69.7532
        self.assertEqual(self.c.excavate_step(self.s,{'observed':{}},(0,68,1),True),'sneak')

    def test_confirm_torch_only_after_inventory_consumption(self):
        from types import SimpleNamespace
        self.c.pending_torch=((0,70,0),2,0)
        self.s['torch']=2
        self.c.observe(self.s,{},SimpleNamespace(last_macro='place_torch'))
        self.assertFalse(self.c.torches)
        self.s['torch']=1;self.s['ticks']=8
        self.c.observe(self.s,{},SimpleNamespace(last_macro='place_torch'))
        self.assertIn((0,70,0),self.c.torches)

    def test_coal_requires_real_inventory_gain(self):
        from types import SimpleNamespace
        self.c.last_inventory={'coal':0,'torch':0};self.s['coal']=1
        self.c.observe(self.s,{},SimpleNamespace(last_macro='mine_hold'))
        self.assertEqual(self.c.coal_mined,1)
        self.s['coal']=2;self.c.observe(self.s,{},SimpleNamespace(last_macro='mine_hold'))
        self.assertEqual(self.c.coal_mined,2)

    def test_no_coal_never_proposes_smelting(self):
        from types import SimpleNamespace
        self.s.update(log=12,planks=8,stick=4,torch=0,coal=0,crafting_table=0,furnace=0,
                      table_near=1,furnace_near=1,table_offset=(-1,0,0),furnace_offset=(1,0,0))
        self.assertEqual(self.c.make_light(self.s,{},SimpleNamespace()),'sneak')
        self.assertEqual(self.c.failure,'no_coal_for_torches')

    def test_only_mined_coal_is_used_to_make_initial_torches(self):
        self.s.update(coal=1,stick=1,torch=0)
        self.assertEqual(self.c.make_light(self.s,{},None),'craft_torch')

    def test_remembered_air_allows_a_tall_open_roof_column(self):
        self.c.known[(0,73,1)]=1
        self.assertIsNone(self.c.clear(self.s,{'observed':{}},(0,73,1)))

    def test_open_roof_proof_does_not_depend_on_stale_sky_light_field(self):
        destination=(0,69,1);self.c.open.add(destination);self.c.daylight_cells.add(destination)
        self.s.update(y=69.,z=1.5,sky=0.,light=0.)
        self.assertIsNone(self.c.excavate_step(self.s,{},destination,True,daylight=True))
        self.assertIsNone(self.c.failure)

    def test_station_placement_avoids_the_room_torch(self):
        self.c.room_base=(0,67,3)
        self.c.room={self.c.local(u,v) for u in range(3) for v in range(2,5)}
        self.c.door=self.c.local(0,2);self.c.torches={self.c.local(1,2)}
        self.c.known={k:1 for k in self.c.room}
        self.c.known.update({add(k,dy=-1):5 for k in self.c.room})
        self.s.update(x=3.5,y=67.,z=4.5,yaw=0.,pitch=0.,crafting_table=1,table_near=0,table_offset=None)
        self.assertEqual(self.c.station_action(self.s,{},None,'table'),'place_table')
        self.assertNotIn(self.c.note['station_target'],self.c.torches)

    def test_flat_branch_length_does_not_count_as_stair_depth(self):
        self.c.path=[(0,70,0),(0,69,1),(0,68,2),(0,68,3),(0,68,4)]
        self.assertEqual(self.c.info()['stairs'],2)

    def test_return_graph_can_reach_room_without_walking_through_station(self):
        self.c.open={(2,67,3),(2,67,4),(3,67,4)}
        self.s.update(x=2.5,y=67.,z=3.5)
        self.assertIn(self.c.route(self.s,(3,67,4)),('turn_right_big','turn_left_big','turn_left','turn_right','creep_forward'))
        self.assertIsNone(self.c.failure)

    def test_high_quarry_face_can_clear_its_visible_lower_obstruction(self):
        import math
        self.s.update(hand='air',pitch=-math.degrees(math.atan2(1.88,1)))
        p={'observed':{(0,73,1):4},'ray':{'hit':'block','type':'dirt','distance':1.08}}
        self.assertEqual(self.c.clear(self.s,p,(0,73,1)),'mine_hold')
        self.assertEqual(self.c.note['clear_visible_obstruction'],(0,72,1))

    def test_coal_search_continues_past_old_time_attempt_and_soil_depth_limits(self):
        from types import SimpleNamespace
        from mc_rl.expert import Expert
        from mc_rl.tasks import get_task
        e=Expert();e.reset(get_task('survive_day'))
        self.c.phase='daylight_cut';self.c.cut_steps=10;self.c.cut_attempts=5
        self.c.path.append((0,66,4));self.c.open.add((0,66,4))
        self.s.update(ticks=15000,wooden_sword=1,y=66.,z=4.5,torch=1)
        self.c.trench.action=lambda *a:'sneak'
        self.assertEqual(self.c.act(e,self.s,{},SimpleNamespace(last_macro='sneak'),None),'sneak')
        self.assertEqual(self.c.phase,'daylight_cut')
        self.assertIsNone(self.c.failure)

    def test_layered_workface_does_not_descend_before_finishing_a_row(self):
        from types import SimpleNamespace
        from mc_rl.expert import Expert
        from mc_rl.tasks import get_task
        e=Expert();e.reset(get_task('survive_day'))
        self.c.phase='daylight_cut';self.s.update(wooden_sword=1)
        self.c.clear=lambda *a:None;self.c.floor=lambda *a:None
        self.c.route=lambda *a:None;self.c.walk=lambda *a:None
        self.c.stone_mined=1
        for _ in range(10):self.c.act(e,self.s,{},SimpleNamespace(last_macro='sneak'),None)
        self.assertTrue(self.c.stone_reached)
        self.assertEqual(self.c.trench.depth,1)
        self.assertEqual(self.c.trench.stage,'return')
        self.c.act(e,self.s,{},SimpleNamespace(last_macro='sneak'),None)
        self.assertEqual(self.c.trench.depth,2)
        self.assertEqual(self.c.trench.index,2)

    def test_opened_roof_still_returns_to_stair_before_lower_excavation(self):
        target=(0,64,6);self.c.roof.target=target;self.c.roof.stage='return'
        self.c.roof.opened.add(target)
        self.c.route=lambda *args:'forward_jump'
        self.c.roof.route_known=lambda *args:(True,'forward_jump')
        self.assertEqual(self.c.roof.action(self.c,self.s,{},target),'forward_jump')

    def test_excavating_rim_support_invalidates_the_old_surface_shortcut(self):
        self.c.open.update({(0,70,1),(1,70,1)})
        self.c.roof.target=(0,66,1);self.c.roof.stage='clear'
        self.c.clear=lambda *args:None;self.c.route=lambda *args:None
        self.c.roof.route_known=lambda *args:(True,None)
        self.c.roof.action(self.c,self.s,{},(0,66,1))
        self.assertNotIn((0,70,1),self.c.open)
        self.assertIn((1,70,1),self.c.open)

    def test_return_from_rim_adds_an_observed_detour_after_direct_route_is_dug(self):
        from mc_rl.daylight_roof import DaylightRoof
        for x,z in ((0,0),(0,2),(1,0),(1,1),(1,2)):
            self.c.known.update({(x,69,z):4,(x,70,z):1,(x,71,z):1,(x,72,z):1})
        self.c.roof.removed_support.add((0,69,1))
        self.c.open.add((0,70,2));self.s.update(z=2.5)
        found,action=DaylightRoof.route_known(self.c,self.s,self.c.entry)
        self.assertTrue(found)
        self.assertIn((1,70,1),self.c.open)
        self.assertIsNone(self.c.failure)

    def test_layered_mining_does_not_call_the_old_rim_scheduler(self):
        from types import SimpleNamespace
        from mc_rl.expert import Expert
        from mc_rl.tasks import get_task
        e=Expert();e.reset(get_task('survive_day'))
        self.c.phase='daylight_cut';self.s.update(wooden_sword=1)
        self.c.roof.action=lambda *args:self.fail('old rim scheduler called')
        self.c.trench.action=lambda *args:'look_up'
        self.assertEqual(self.c.act(e,self.s,{},SimpleNamespace(last_macro='sneak'),None),'look_up')

    def test_route_holds_next_waypoint_until_physically_reached(self):
        self.c.open.update({(0,70,1),(0,70,2),(1,70,0),(1,70,1),(1,70,2)})
        self.c.route(self.s,(0,70,2))
        waypoint=self.c.route_waypoint
        self.s.update(z=1.01,yaw=90.)
        self.c.route(self.s,(0,70,2))
        self.assertEqual(self.c.route_waypoint,waypoint)

    def test_revisiting_open_mine_cell_routes_around_placed_stations(self):
        target=(0,70,3);self.c.open.add(target)
        self.c.route=lambda *args:'turn_left'
        self.assertEqual(self.c.excavate_step(self.s,{},target,False),'turn_left')

    def test_surface_rim_route_requires_observed_floor_and_headroom(self):
        from mc_rl.daylight_roof import DaylightRoof
        for z in range(5):
            for x in (0,1):
                for y in (70,71,72,73):self.c.known[(x,y,z)]=1
                self.c.known[(x,69,z)]=4
        target=(0,66,4)
        result=DaylightRoof.rim_path(self.c,self.s,target)
        self.assertIsNotNone(result)
        goal,path=result
        self.assertEqual(goal[1],self.c.entry[1])
        self.assertNotEqual((goal[0],goal[2]),(target[0],target[2]))
        self.c.known={k:v for k,v in self.c.known.items() if k[1]!=69}
        self.assertIsNone(DaylightRoof.rim_path(self.c,self.s,target))

    def test_grass_intercepting_the_crosshair_is_cleared_before_the_ore_face(self):
        self.s['hand']='air'
        p={'observed':{(0,69,1):5},'ray':dict(hit='block',type='vegetation',distance=.8)}
        self.assertEqual(self.c.clear(self.s,p,(0,69,1)),'mine_hold')
        self.assertTrue(self.c.note['clear_grass_in_crosshair'])

    def test_ray_distinguishes_grass_torch_and_grid_air(self):
        from mc_rl.privileged import _build_handlers,encode_block
        _,_,ray=_build_handlers()
        self.assertEqual(encode_block('tallgrass'),1)
        self.assertEqual(ray().from_hero({'LineOfSight':dict(hitType='block',type='tallgrass',distance=.8,inRange=True)})[1],13)
        self.assertEqual(ray().from_hero({'LineOfSight':dict(hitType='block',type='torch',distance=.8,inRange=True)})[1],14)

    def test_site_remembers_floor_after_lifting_gaze_under_trees(self):
        from types import SimpleNamespace
        from mc_rl.expert import Expert
        from mc_rl.tasks import get_task
        e=Expert();e.reset(get_task('survive_day'));e.nav.scout=lambda *a,**kw:'forward'
        self.c.phase='site';self.c.known[(0,69,0)]=4;self.s.update(sky=0.,pitch=20.)
        self.assertEqual(self.c.act(e,self.s,{},SimpleNamespace(last_macro='look_up'),None),'forward')

    def test_entry_can_face_previously_seen_nearby_rock(self):
        self.c.initialize(self.s,heading=-90)
        self.assertEqual(self.c.direction,(1,0,0))

    def test_missing_carried_table_can_be_rebuilt_in_the_workroom(self):
        self.s.update(crafting_table=0,table_near=0,table_offset=None,planks=4,log=3)
        self.assertEqual(self.c.station_action(self.s,{},None,'table'),'craft_table')

    def test_supplies_update_real_table_placement_before_packing(self):
        from types import SimpleNamespace
        from mc_rl.expert import Expert
        from mc_rl.tasks import get_task
        e=Expert();e.reset(get_task('survive_day'));self.c.phase='supplies'
        e._pack_table=lambda *unused:'sneak'
        self.s.update(wooden_sword=1,wooden_pickaxe=1)
        self.assertEqual(self.c.act(e,self.s,{},SimpleNamespace(last_macro='noop'),SimpleNamespace(events={'table_placed':1})),'sneak')
        self.assertEqual(e.table_placements,1)

    def test_every_macro_uses_only_original_course_actions(self):
        try:
            from survive_day.survive_specs import SurviveDayEnvSpec
            from mc_rl.macros import MACROS,expand
            spec=SurviveDayEnvSpec(world_seed=88771)
        except ModuleNotFoundError:self.skipTest('MineRL is optional')
        self.assertNotIn('smelt_charcoal',MACROS)
        self.s.update(dirt=4,cobblestone=12,coal=1,log=10,stick=3,planks=8,beef=3)
        for name in MACROS:
            for override in expand(name,self.s,8):
                action=spec.action_space.no_op();action.update(override)
                self.assertTrue(spec.action_space.contains(action),(name,override))
