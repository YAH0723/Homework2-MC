import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mc_rl.macros import MACROS, expand
from mc_rl.privileged import GRID_CELLS, GRID_SHAPE, grid_index, extract, _build_handlers
from mc_rl.visible_tree import VisibleTreePolicy, crosshair_tree, direct_corridor, projected_trunk_width
from scripts.collect_route3 import NativeEnv, archive, save
from scripts.export_route3 import export
from scripts.check_route3 import check
from tests.test_route3_capture import Synthetic128
from mc_rl.grid_tracking import GridTracker


def scene():
    state=dict(x=.5,y=64.,z=.5,yaw=0.,pitch=0.,log=0.,ticks=0.)
    grid=np.ones(GRID_CELLS,dtype=np.int8)
    grid.reshape(GRID_SHAPE[1],GRID_SHAPE[2],GRID_SHAPE[0])[11,:,:]=4
    for y in range(4):grid[grid_index(0,y,10)]=2
    priv=extract(dict(priv_grid=grid,location_stats=dict(xpos=.5,ypos=64.,zpos=.5)))
    return state,priv


class TestVisibleTree(unittest.TestCase):
    def test_first_crosshair_tree_stops_rotation_and_locks_column(self):
        state,priv=scene()
        # Closer off-screen trunk must not redirect the teacher.
        priv['logs'].append((-3.,1.5,0.))
        policy=VisibleTreePolicy()
        self.assertEqual(policy.act(state,priv,SimpleNamespace(last_macro='noop')),'noop')
        self.assertEqual(policy.column,(0,10))
        self.assertEqual(policy.audit['event'],'visible_tree_locked')
        self.assertEqual(policy.phase,'approach')

    def test_wall_or_leaves_occlude_tree(self):
        state,priv=scene()
        for code in (3,4,5):
            priv['grid'][grid_index(0,1,5)]=code
            self.assertIsNone(crosshair_tree(state,priv))
        priv['grid'][grid_index(0,1,5)]=1
        self.assertEqual(crosshair_tree(state,priv)['world'],(0,65,10))

    def test_range_is_horizontal_and_width_threshold_is_explicit(self):
        state,priv=scene()
        self.assertIsNone(crosshair_tree(state,priv,radius=8))
        self.assertGreater(projected_trunk_width(14),2.)
        self.assertLess(projected_trunk_width(20),2.)

    def test_exposed_trunk_above_horizon_is_aligned_before_lock(self):
        state,priv=scene();priv['grid'][priv['grid']==2]=1
        priv['grid'][grid_index(0,2,10)]=2
        priv['logs']=[(0.,2.5,10.)]
        policy=VisibleTreePolicy();memory=SimpleNamespace(last_macro='noop')
        self.assertIsNone(crosshair_tree(state,priv))
        self.assertEqual(policy.act(state,priv,memory),'fine_up')
        self.assertEqual(policy.phase,'align_scan')
        self.assertIsNone(policy.column)
        for _ in range(8):
            state['pitch']-=1.
            action=policy.act(state,priv,memory)
            if action=='noop':break
        self.assertEqual(policy.column,(0,10))
        self.assertEqual(policy.audit['event'],'visible_tree_locked')

    def test_vertical_candidate_behind_wall_is_never_aimed_at(self):
        state,priv=scene();priv['grid'][priv['grid']==2]=1
        priv['grid'][grid_index(0,2,10)]=2;priv['logs']=[(0.,2.5,10.)]
        priv['grid'][grid_index(0,2,5)]=5
        policy=VisibleTreePolicy()
        self.assertEqual(policy.act(state,priv,SimpleNamespace(last_macro='noop')),'scan_right')
        self.assertEqual(policy.phase,'scan')

    def test_visible_tree_across_water_is_not_a_walkable_target(self):
        state,priv=scene()
        for x in (-1,0,1):priv['grid'][grid_index(x,-1,4)]=7
        self.assertFalse(direct_corridor(state,priv,[.5,65.5,10.5])['clear'])
        policy=VisibleTreePolicy()
        self.assertEqual(policy.act(state,priv,SimpleNamespace(last_macro='noop')),'scan_right')
        self.assertIsNone(policy.column)

    def test_one_block_step_uses_body_edge_support_under_canopy(self):
        state,priv=scene()
        priv['grid'][grid_index(-1,0,0)]=4
        cells=priv['grid'].reshape(GRID_SHAPE[1],GRID_SHAPE[2],GRID_SHAPE[0])
        cells[15,:,:]=3  # Three blocks above original feet; two above the step.
        route=direct_corridor(state,priv,[-.5,65.5,2.5],stop_distance=.3)
        self.assertTrue(route['clear'])
        self.assertTrue(route['jump'])

    def test_no_attack_outside_reach(self):
        state,priv=scene()
        policy=VisibleTreePolicy()
        memory=SimpleNamespace(last_macro='noop')
        policy.act(state,priv,memory)
        self.assertNotEqual(policy.act(state,priv,memory),'chop')

    def test_approach_keeps_forward_held_over_step(self):
        state,priv=scene()
        for z in range(1,10):priv['grid'][grid_index(0,0,z)]=4
        policy=VisibleTreePolicy()
        memory=SimpleNamespace(last_macro='noop')
        self.assertEqual(policy.act(state,priv,memory),'noop')
        state['pitch']=1.
        self.assertEqual(policy.act(state,priv,memory),'forward_jump')
        memory.last_macro='forward_jump'
        # Airborne eye position changes the pitch required to centre the trunk.
        airborne=dict(state,y=64.75)
        relative=dict(priv,grid_offset=(-.5,-.75,-.5),logs=[(x,y-.75,z) for x,y,z in priv['logs']])
        self.assertEqual(policy.act(airborne,relative,memory),'forward')
        self.assertEqual(policy.audit['event'],'approach_airborne')

    def test_full_sweep_then_safe_observation_move(self):
        state,priv=scene()
        priv['grid'][priv['grid']==2]=1
        policy=VisibleTreePolicy()
        policy.scan_degrees=359.;policy.previous_scan_yaw=-1.
        self.assertEqual(policy.act(state,priv,SimpleNamespace(last_macro='noop')),'noop')
        self.assertEqual(policy.phase,'reposition')
        state['pitch']=0.
        self.assertEqual(policy.act(state,priv,SimpleNamespace(last_macro='noop')),'forward')

    def test_native_ray_keeps_visible_but_out_of_reach_tree(self):
        _,_,ray=_build_handlers()
        data=ray().from_hero(dict(LineOfSight=dict(hitType='block',type='log',inRange=False,distance=10.)))
        np.testing.assert_allclose(data,[1,2,10])

    def test_uphill_aim_requires_fresh_trunk_hit_before_chopping(self):
        state,priv=scene()
        state.update(x=.5526,z=.3217,yaw=-87.,pitch=-44.)
        grid=priv['grid']
        grid[grid==2]=1
        grid[grid_index(3,3,0)]=4
        grid[grid_index(3,4,0)]=2
        priv=extract(dict(priv_grid=grid,location_stats=dict(xpos=state['x'],ypos=64.,zpos=state['z'])))
        memory=SimpleNamespace(last_macro='noop')
        for obscured in (True,False):
            policy=VisibleTreePolicy()
            policy.phase='approach'
            policy.column=(3,0)
            self.assertEqual(policy.act(state,priv,memory),'fine_up')
            after=dict(state,pitch=-45.)
            ray=dict(hit='block',type='dirt',distance=1.) if obscured else None
            self.assertEqual(policy.act(after,dict(priv,ray=ray),memory),'noop' if obscured else 'chop')

    def test_enclosed_player_reports_blocked_without_ending_episode(self):
        state,priv=scene()
        priv['grid'][priv['grid']==2]=1
        for x in (-1,0,1):
            for z in (-1,0,1):
                if x==z==0:continue
                for y in (0,1):priv['grid'][grid_index(x,y,z)]=5
        policy=VisibleTreePolicy();policy.phase='reposition'
        self.assertEqual(policy.act(state,priv,SimpleNamespace(last_macro='noop')),'noop')
        self.assertFalse(policy.finished)
        self.assertEqual(policy.audit['event'],'skill_blocked')
        self.assertEqual(policy.skill_status,'blocked')

    def test_land_walk_has_no_periodic_sweep(self):
        state,priv=scene()
        priv['grid'][priv['grid']==2]=1
        priv['logs']=[]
        policy=VisibleTreePolicy()
        policy.phase='reposition'
        memory=SimpleNamespace(last_macro='noop')
        for _ in range(80):
            memory.last_macro=policy.act(state,priv,memory)
            self.assertEqual(memory.last_macro,'forward')
            state['z']+=1.
            self.assertEqual(policy.land_yaw,0.)

    def test_walking_detects_side_trunk_then_locks_only_after_turn(self):
        state,priv=scene()
        state['yaw']=50.
        policy=VisibleTreePolicy()
        policy.phase='reposition'
        memory=SimpleNamespace(last_macro='forward')
        for i in range(12):
            action=policy.act(state,priv,memory)
            if i==0:self.assertEqual(policy.audit['event'],'tree_in_view')
            if action=='noop':break
            self.assertIsNone(policy.column)
            self.assertIn(action,('turn_left','scan_left','fine_left'))
            state['yaw']+=expand(action,state,2)[0]['camera'][1]*2
            memory.last_macro=action
        self.assertEqual(policy.column,(0,10))
        self.assertEqual(policy.phase,'approach')

    def test_outside_view_or_occluded_trunk_does_not_interrupt_walk(self):
        state,priv=scene()
        policy=VisibleTreePolicy()
        policy.phase='reposition'
        state['yaw']=80.
        policy.land_yaw=80.
        memory=SimpleNamespace(last_macro='forward')
        self.assertEqual(policy.act(state,priv,memory),'forward')
        policy.land_yaw=state['yaw']=45.
        for y in range(4):priv['grid'][grid_index(0,y,5)]=5
        self.assertEqual(policy.act(state,priv,memory),'forward')
        self.assertEqual(policy.phase,'reposition')

    def test_water_interrupts_land_heading_before_entry(self):
        state,priv=scene()
        policy=VisibleTreePolicy()
        policy.phase='reposition'
        policy.land_yaw=0.
        for x in range(-5,6):priv['grid'][grid_index(x,-1,1)]=7
        action=policy.act(state,priv,SimpleNamespace(last_macro='forward'))
        self.assertIn(action,('turn_left','turn_right'))
        self.assertEqual(policy.audit['event'],'land_heading_selected')
        self.assertGreaterEqual(abs(policy.land_yaw),75.)

    def test_fine_one_degree_and_legacy_fifteen_degree(self):
        for repeat in (2,8):
            self.assertAlmostEqual(expand('fine_right',dict(pitch=0),repeat)[0]['camera'][1]*repeat,1.)
            self.assertAlmostEqual(expand('turn_right',dict(pitch=0),repeat)[0]['camera'][1]*repeat,15.)
            self.assertAlmostEqual(expand('scan_right',dict(pitch=0),repeat)[0]['camera'][1]*repeat,3.)

    def test_lagging_grid_does_not_move_locked_tree_when_player_jumps(self):
        state,priv=scene();tracker=GridTracker()
        tracker.update(state,priv)
        state=dict(state,y=65.2,z=1.1)
        lagged=extract(dict(priv_grid=priv['grid'],location_stats=dict(xpos=state['x'],ypos=state['y'],zpos=state['z'])))
        corrected=tracker.update(state,lagged)
        self.assertEqual(corrected['grid_anchor']['origin'],[0,64,0])
        self.assertEqual(corrected['grid_anchor']['correction'],[0,-1,-1])
        self.assertEqual(crosshair_tree(state,corrected)['world'],(0,66,10))
        for point in corrected['logs']:
            self.assertAlmostEqual(state['z']+point[2],10.5)
        # The next voxel message catches up; the tree still remains in column (0,10).
        fresh=np.ones_like(priv['grid']).reshape(GRID_SHAPE[1],GRID_SHAPE[2],GRID_SHAPE[0])
        old=priv['grid'].reshape(fresh.shape)
        fresh[:-1,:-1,:]=old[1:,1:,:]
        next_priv=extract(dict(priv_grid=fresh.reshape(-1),location_stats=dict(xpos=state['x'],ypos=state['y'],zpos=state['z'])))
        corrected=tracker.update(state,next_priv)
        self.assertEqual(corrected['grid_anchor']['origin'],[0,65,1])
        self.assertEqual(crosshair_tree(state,corrected)['world'],(0,66,10))

    def test_new_contract_roundtrip_and_missing_version_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            job=dict(task='wood',seed=8002,steps=3,split='train',goal_logs=3)
            manifest=dict(jobs=[job],macros=MACROS,native=128,repeat=2,action_contract='visual47-scan3-v2')
            save(root/'manifest.json',manifest)
            env=NativeEnv(lambda seed:Synthetic128(seed=seed,action_repeat=2),record=True,pov_size=128,
                          action_count=47,action_repeat=2)
            try:archive(job,env,root/'ep',full_audit=True,teacher_options=dict(visual_first=True))
            finally:env.close()
            self.assertEqual(json.loads((root/'ep/result.json').read_text())['episode']['survival_steps'],6)
            meta=export(root/'ep',root/'paired')
            self.assertEqual(meta['action_count'],47)
            self.assertEqual(check(root/'paired',{})[1],meta['rows'])
            with np.load(root/'ep/raw/000000.npz') as data:
                self.assertEqual(data['mask'].shape,(47,))
                self.assertNotIn('grid',data.files)
                self.assertNotIn('visible_tree',data.files)
            manifest.pop('action_contract');save(root/'manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'contract'):export(root/'ep',root/'bad')
