"""Regression scenes from the user's real observations, plus bounded camera tests.
Synthetic leaf removal verifies action selection only, never game success.
"""
import json,math,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from mc_rl.visible_tree import VisibleTreePolicy,cast_grid,direct_corridor
from mc_rl.privileged import grid_index
from mc_rl.macros import expand
ROOT=Path(__file__).with_name('wood_fixtures')

def scene(seed,row):
    with np.load(ROOT/f'{seed}_{row}.npz') as p:
        s=json.loads(str(p['state_json']))
        v=dict(grid=p['grid'].copy(),grid_offset=p['grid_offset'].copy(),logs=p['logs'].copy(),
               entities=json.loads(str(p['entities_json'])),ray=json.loads(str(p['ray_json'])))
        ctx=json.loads(str(p['expert_before_json']))
    return s,v,SimpleNamespace(**ctx['memory'])

def tracked(seed,lock,row):
    s,v,m=scene(seed,lock);policy=VisibleTreePolicy();policy.audit={}
    assert policy.acquire(s,v)
    s,v,m=scene(seed,row);policy.work_since=s['ticks']
    policy.phase='chop';policy.last_chop_point=list(policy.target)
    policy.last_trunk_attack=s['ticks']
    return policy,s,v,m

class TestWoodFeedback(unittest.TestCase):
    def test_real_7504_retains_connected_branch_after_column_disappears(self):
        p,s,v,m=tracked(7504,705,768)
        self.assertEqual(p.tree_blocks,{(223,72,313),(224,72,313)})
        self.assertNotEqual(p.act(s,v,m),'noop')
        self.assertEqual(p.audit['event'],'clear_leaf_aim')
        self.assertEqual(p.column,(224,313))

    def test_real_7512_keeps_tree_behind_reachable_leaf(self):
        p,s,v,m=tracked(7512,241,283)
        p.act(s,v,m)
        self.assertEqual(p.audit['event'],'clear_leaf_aim')
        self.assertEqual(p.column,(15,279))
        self.assertNotEqual(p.phase,'scan')

    def test_real_7505_corridor_checks_past_old_stop_distance(self):
        p,s,v,m=tracked(7505,51,180)
        point=[s['x']+v['entities'][0]['dx'],71.,s['z']+v['entities'][0]['dz']]
        self.assertTrue(direct_corridor(s,v,point,1.2)['clear'])
        self.assertFalse(direct_corridor(s,v,point,.35)['clear'])
        p.act(s,v,m)
        self.assertIn(p.audit['event'],('clear_leaf_aim','clear_trunk_aim'))
        self.assertIsNotNone(p.pickup_target)

    def test_camera_closed_loop_clears_tracked_overhead_log_on_real_7505_geometry(self):
        p,s,v,m=tracked(7505,51,180)
        v['ray']=None
        seen=[]
        for _ in range(100):
            a=p.act(s,v,m);seen.append(a)
            if a=='chop':break
            self.assertNotEqual(p.phase,'scan')
            for native in expand(a,s,2):
                if 'camera' in native:
                    s['pitch']+=float(native['camera'][0])*2
                    s['yaw']+=float(native['camera'][1])*2
            s['yaw']=(s['yaw']+180)%360-180
            s['ticks']+=2;m.last_macro=a
        self.assertEqual(seen[-1],'chop')
        self.assertEqual(p.audit['event'],'clear_trunk_chop')
        self.assertEqual(cast_grid(s,v,max_distance=4).get('code'),2)
        self.assertIn(tuple(cast_grid(s,v,max_distance=4)['world']),p.tree_blocks)

    def test_clearance_then_route_checked_with_new_observation(self):
        p,s,v,m=tracked(7505,51,180);v['ray']=None
        removed=[]
        for _ in range(150):
            a=p.act(s,v,m)
            if a in ('forward','forward_jump'):
                self.assertTrue(direct_corridor(s,v,p.pickup_target,.35,True)['clear']);break
            if a=='chop':
                self.assertIn(p.audit['event'],('clear_leaf_chop','clear_trunk_chop'))
                cell=cast_grid(s,v,max_distance=4)['cell']
                self.assertIn(v['grid'][grid_index(*cell)],(2,3))
                v['grid'][grid_index(*cell)]=1;removed.append(cell)
                origin=[round(s[k]+v['grid_offset'][j]) for j,k in enumerate(('x','y','z'))]
                removed_world=tuple(c+o for c,o in zip(cell,origin))
                v['logs']=np.asarray([q for q in v['logs'] if tuple(math.floor(s[k]+q[j]+1e-5) for j,k in enumerate(('x','y','z')))!=removed_world]).reshape(-1,3)
            for native in expand(a,s,2):
                if 'camera' in native:
                    s['pitch']+=float(native['camera'][0])*2;s['yaw']+=float(native['camera'][1])*2
            s['yaw']=(s['yaw']+180)%360-180;s['ticks']+=12 if a=='chop' else 2;m.last_macro=a
            self.assertNotEqual(p.phase,'scan')
        self.assertTrue(removed)
        self.assertIn(a,('forward','forward_jump'))

    def test_pickup_does_not_aim_at_item_height(self):
        p,s,v,m=tracked(7505,51,180)
        s['pitch']=0.;s['yaw']=math.degrees(math.atan2(-v['entities'][0]['dx'],v['entities'][0]['dz']))
        with patch('mc_rl.visible_tree.direct_corridor',return_value=dict(clear=True,jump=False)):
            self.assertEqual(p.act(s,v,m),'forward')
            v['entities'][0]['dy']+=.5;s['ticks']+=2;m.last_macro='forward'
            self.assertEqual(p.act(s,v,m),'forward')

    def test_no_progress_timeout_cannot_be_refreshed_by_chop(self):
        p,s,v,m=tracked(7505,51,180)
        p.act(s,v,m);deadline=p.pickup_deadline
        s['ticks']=deadline;m.last_macro='chop';p.last_attack_kind='trunk'
        p.act(s,v,m)
        self.assertEqual(p.phase,'scan');self.assertEqual(p.audit['reason'],'pickup_timeout')

    def test_static_tree_has_finite_budget(self):
        p,s,v,m=tracked(7504,705,768)
        p.act(s,v,m);s['ticks']=p.work_since+320
        p.act(s,v,m)
        self.assertEqual(p.audit.get('reason'),'tree_no_progress_timeout')

    def test_missing_drop_retains_target_until_inventory_confirmation(self):
        p,s,v,m=tracked(7512,241,283);p.act(s,v,m)
        self.assertIsNotNone(p.pickup_target)
        v['entities']=[]
        for _ in range(3):s['ticks']+=2;p.act(s,v,m)
        self.assertIsNotNone(p.pickup_target)
        self.assertEqual(p.pickup_goal,1)
        self.assertEqual(p.column,(15,279))
        s['log']=1;p.act(s,v,m)
        self.assertIsNone(p.pickup_target)
        self.assertEqual(p.audit['event'],'pickup_inventory_confirmed')

    def test_leaf_clear_does_not_dig_solid_or_distant_blocks(self):
        p,s,v,m=tracked(7505,51,180)
        self.assertIsNone(p.clear_obstacle(s,v,[137.5,69.5,217.5]))
        self.assertIsNone(p.clear_obstacle(s,v,[130.5,69.5,211.5]))

    def test_reset_has_no_pickup_or_previous_tree(self):
        p,s,v,m=tracked(7505,51,180);p.act(s,v,m)
        fresh=VisibleTreePolicy()
        self.assertIsNone(fresh.pickup_target);self.assertFalse(fresh.tree_blocks)
        self.assertIsNone(fresh.work_since)

    def test_verified_visible_branch_can_replace_exhausted_column(self):
        p,s,v,m=tracked(7504,705,768)
        # Unit scene removes only foliage, keeping the recorded logs and ground.
        v['grid'][v['grid']==3]=1;v['ray']=None
        p.act(s,v,m)
        self.assertEqual(p.audit['event'],'connected_branch_selected')
        self.assertEqual(p.column,(223,313))

if __name__=='__main__':unittest.main()
