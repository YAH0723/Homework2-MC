"""Terrain classification and non-terminal skill failures. No game-success claims."""
import io,json,tempfile,unittest,math
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from mc_rl.privileged import (encode_block,encode_grid_with_diagnostics,reset_sensor_diagnostics,
    sensor_diagnostics,grid_index,GRID_CELLS,extract)
from mc_rl.visible_tree import VisibleTreePolicy,cast_grid,direct_corridor
from mc_rl.macros import expand
from tests.test_visible_tree import scene
from tests.test_route3_capture import Synthetic128
from scripts.collect_route3 import NativeEnv,archive

class TestTerrainRecovery(unittest.TestCase):
    def tearDown(self):reset_sensor_diagnostics()

    def test_named_vine_is_separate_from_air_and_other(self):
        self.assertEqual(encode_block('vine'),10)
        self.assertEqual(encode_block('minecraft:vine'),10)
        self.assertEqual(encode_block('VINE'),10)
        self.assertNotEqual(encode_block('vine'),encode_block('air'))
        self.assertEqual(encode_block('unrecognized_solid'),0)

    def test_unknown_material_is_not_blindly_passable(self):
        s,v=scene();v['grid'][grid_index(0,1,0)]=0
        self.assertEqual(cast_grid(s,v)['code'],0)
        self.assertEqual(cast_grid(s,v)['distance'],0.)

    def test_body_vine_does_not_create_zero_distance_wall(self):
        s,v=scene();v['grid'][grid_index(0,1,0)]=10
        hit=cast_grid(s,v)
        self.assertEqual(hit['code'],2);self.assertGreater(hit['distance'],1)

    def test_vines_do_not_block_known_supported_walking(self):
        s,v=scene()
        for z in (1,2):
            for y in (0,1):v['grid'][grid_index(0,y,z)]=10
        self.assertTrue(direct_corridor(s,v,(.5,64.,2.5),0.,True)['clear'])

    def test_vines_are_not_a_floor(self):
        s,v=scene()
        for x in (-1,0,1):
            for z in (1,2):v['grid'][grid_index(x,-1,z)]=10
        self.assertFalse(direct_corridor(s,v,(.5,64.,2.5),0.,True)['clear'])

    def test_native_vine_is_removed_with_short_action(self):
        s,v=scene();v['ray']=dict(hit='block',type='vine',distance=.6)
        p=VisibleTreePolicy();a=p.act(s,v,SimpleNamespace(last_macro='noop'))
        self.assertEqual(a,'mine_hold');self.assertEqual(p.audit['event'],'clear_vine_contact')
        self.assertEqual(len(expand(a,s,2)),1)

    def test_contact_clear_has_a_budget(self):
        s,v=scene();v['ray']=dict(hit='block',type='vine',distance=.6)
        p=VisibleTreePolicy();m=SimpleNamespace(last_macro='mine_hold')
        for _ in range(8):self.assertEqual(p.act(s,v,m),'mine_hold');s['ticks']+=2
        self.assertNotEqual(p.act(s,v,m),'mine_hold')

    def test_unknown_native_names_and_nearby_cells_survive_coding(self):
        cells=['air']*GRID_CELLS
        cells[grid_index(0,1,0)]='custom_foliage';cells[grid_index(8,3,8)]='unusual_rock'
        cells[grid_index(0,0,1)]='vine';coded=encode_grid_with_diagnostics(cells)
        d=sensor_diagnostics()
        self.assertEqual(coded[grid_index(0,0,1)],10)
        self.assertEqual(d['unknown_block_types'],{'custom_foliage':1,'unusual_rock':1})
        self.assertIn(dict(cell=[0,1,0],name='custom_foliage'),d['unknown_nearby_cells'])
        self.assertFalse(any(c['name']=='unusual_rock' for c in d['unknown_nearby_cells']))

    def test_sensor_diagnostics_reset_and_copy(self):
        cells=['air']*GRID_CELLS;cells[grid_index(0,1,0)]='unknown'
        encode_grid_with_diagnostics(cells);copy=sensor_diagnostics();reset_sensor_diagnostics()
        self.assertEqual(sensor_diagnostics()['unknown_block_types'],{})
        self.assertEqual(copy['unknown_block_types'],{'unknown':1})

    def test_vine_ray_keeps_distinct_name(self):
        out=extract(dict(priv_grid=np.ones(GRID_CELLS,dtype=np.int8),
                         priv_ray=np.array([1,10,1],np.float32),location_stats={}))
        self.assertEqual(out['ray']['type'],'vine')

    def test_enclosed_skill_reports_failure_without_ending_episode(self):
        s,v=scene();v['grid'][v['grid']==2]=1;v['logs']=[]
        for x in (-1,0,1):
            for z in (-1,0,1):
                if x==z==0:continue
                for y in (0,1):v['grid'][grid_index(x,y,z)]=5
        p=VisibleTreePolicy();p.phase='reposition';m=SimpleNamespace(last_macro='noop')
        self.assertEqual(p.act(s,v,m),'noop');self.assertEqual(p.skill_status,'blocked')
        self.assertFalse(p.finished)
        s['ticks']+=2;p.act(s,v,m)
        self.assertEqual(p.audit['event'],'recovery_observe');self.assertFalse(p.finished)
        s['ticks']=p.recovery_wait_until;p.act(s,v,m)
        self.assertGreaterEqual(p.recovery_attempts,2);self.assertFalse(p.finished)

    def test_known_safe_history_can_be_retraced(self):
        s,v=scene();p=VisibleTreePolicy();p.safe_positions=[[.5,64.,-1.5]]
        a=p.backtrack_action(s,v)
        self.assertIsNotNone(a);self.assertEqual(p.skill_status,'recovering')
        self.assertEqual(p.backtrack_target,[.5,64.,-1.5])
        s['x'],s['z']=.5,-1.5
        self.assertEqual(p.backtrack_action(s,v),'noop')
        self.assertEqual(p.audit['event'],'recovery_backtrack_arrived')

    def test_unsafe_history_does_not_override_current_route(self):
        s,v=scene();p=VisibleTreePolicy();p.safe_positions=[[.5,64.,-1.5]]
        for x in (-1,0,1):
            for y in (0,1):v['grid'][grid_index(x,y,-1)]=5
        self.assertIsNone(p.backtrack_action(s,v))

    def test_collector_does_not_stop_at_legacy_finished_flag(self):
        def old_finished(policy,*args,**kwargs):policy.finished=True;return 'noop'
        env=NativeEnv(lambda seed:Synthetic128(seed=seed,action_repeat=2),record=True,pov_size=128,action_count=47,action_repeat=2)
        try:
            with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()),patch.object(VisibleTreePolicy,'act',old_finished):
                folder=Path(d)/'ep';archive(dict(task='wood',seed=8110,steps=3,split='dev',goal_logs=3),env,folder,teacher_options=dict(visual_first=True))
                r=json.loads((folder/'result.json').read_text())
                self.assertEqual(r['rows'],3);self.assertEqual(r['stop'],'collector_limit')
        finally:env.close()

    def test_recorded_eye_cell_conflict_remains_unknown_without_raw_type(self):
        with np.load(Path(__file__).with_name('terrain_fixtures')/'7526_201.npz') as x:
            state=json.loads(str(x['state_json']))
            priv=dict(grid=x['grid'].copy(),grid_offset=x['grid_offset'],logs=x['logs'],
                      ray=json.loads(str(x['ray_json'])),entities=json.loads(str(x['entities_json'])))
            mem=SimpleNamespace(**json.loads(str(x['expert_before_json']))['memory'])
        hit=cast_grid(state,priv)
        self.assertEqual(hit['code'],0);self.assertEqual(hit['distance'],0)
        original=priv['grid'].copy();p=VisibleTreePolicy();p.phase='reposition'
        p.act(state,priv,mem)
        self.assertFalse(p.finished);self.assertEqual(p.skill_status,'blocked')
        np.testing.assert_array_equal(original,priv['grid'])

    def test_diagnostics_stay_out_of_student_samples(self):
        env=NativeEnv(lambda seed:Synthetic128(seed=seed,action_repeat=2),record=True,pov_size=128,action_count=47,action_repeat=2)
        try:
            with tempfile.TemporaryDirectory() as d,redirect_stdout(io.StringIO()):
                folder=Path(d)/'ep';archive(dict(task='wood',seed=8111,steps=2,split='dev',goal_logs=3),env,folder,full_audit=True,teacher_options=dict(visual_first=True))
                with np.load(folder/'teacher-input/000000.npz') as x:self.assertIn('sensor_diagnostics_json',x.files)
                with np.load(folder/'raw/000000.npz') as x:
                    self.assertEqual(x['vec'].shape,(67,));self.assertEqual(x['mask'].shape,(47,))
                    self.assertNotIn('sensor_diagnostics_json',x.files)
        finally:env.close()

if __name__=='__main__':unittest.main()
