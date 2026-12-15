"""Canopy recovery from recorded 7526 geometry. Synthetic updates test decisions only."""
import json,math,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mc_rl.visible_tree import VisibleTreePolicy,cast_grid
from mc_rl.macros import expand,MACROS,action_mask
from mc_rl.privileged import grid_index,GRID_CELLS,extract
from tests.test_visible_tree import scene

def recorded(row=120):
    with np.load(Path(__file__).with_name('canopy_fixtures')/f'7526_{row}.npz') as p:
        s=json.loads(str(p['state_json']));ctx=json.loads(str(p['expert_before_json']))
        v=dict(grid=p['grid'].copy(),grid_offset=p['grid_offset'],logs=p['logs'].copy(),
               ray=json.loads(str(p['ray_json'])),entities=json.loads(str(p['entities_json'])))
    q=VisibleTreePolicy();q.canopy_since=0;q.phase='reposition'
    return q,s,v,SimpleNamespace(**ctx['memory'])

def turn(s,a):
    for action in expand(a,s,2):
        if 'camera' in action:s['pitch']+=float(action['camera'][0])*2;s['yaw']+=float(action['camera'][1])*2
    s['yaw']=(s['yaw']+180)%360-180;s['ticks']+=2

class TestCanopyDescent(unittest.TestCase):
    def test_real_7526_starts_downward_recovery_after_sweep(self):
        p,s,v,m=recorded();a=p.act(s,v,m)
        self.assertTrue(p.canopy_active);self.assertEqual(a,'look_down')
        self.assertEqual(p.audit['event'],'canopy_look_down')

    def test_real_canopy_geometry_selects_short_leaf_mining(self):
        p,s,v,m=recorded();v['ray']=None
        for _ in range(15):
            a=p.act(s,v,m)
            if a=='mine_hold':break
            turn(s,a);m.last_macro=a
        self.assertEqual(a,'mine_hold');self.assertEqual(p.audit['event'],'canopy_clear_leaf')
        hit=cast_grid(s,v,max_distance=3.)
        self.assertEqual(hit['code'],3)
        self.assertTrue(p.safe_canopy_descent(s,v,hit['world']))
        self.assertEqual(len(expand(a,s,2)),1)
        self.assertTrue(action_mask(s)[MACROS.index(a)])

    def test_each_recorded_rooftop_has_a_checked_option(self):
        for row in (120,200,600):
            p,s,v,m=recorded(row);v['ray']=None;p.canopy_since=s['ticks']-240
            for _ in range(50):
                a=p.act(s,v,m)
                if a in ('mine_hold','noop') and p.audit.get('event') in ('canopy_clear_leaf','canopy_trunk_acquired'):break
                turn(s,a);m.last_macro=a
            self.assertIn(p.audit.get('event'),('canopy_clear_leaf','canopy_trunk_acquired'))

    def test_recorded_canopy_edge_without_safe_footprint_does_not_dig(self):
        p,s,v,m=recorded(1199);p.canopy_since=s['ticks']-240
        a=p.act(s,v,m)
        self.assertEqual(p.audit['event'],'canopy_no_safe_descent')
        self.assertEqual(a,'noop');self.assertFalse(p.canopy_active)

    def test_airborne_frame_releases_attack(self):
        p,s,v,m=recorded();p.canopy_active=True;p.canopy_started=s['ticks'];p.canopy_progress=s['ticks']
        s['y']+=.4;m.last_macro='mine_hold'
        self.assertEqual(p.act(s,v,m),'noop');self.assertEqual(p.audit['event'],'canopy_wait_landing')

    def test_leaf_removal_is_real_progress(self):
        p,s,v,m=recorded();v['ray']=None;s['pitch']=90
        p.canopy_active=True;p.canopy_started=s['ticks'];p.canopy_progress=s['ticks']
        self.assertEqual(p.act(s,v,m),'mine_hold')
        cell=p.canopy_block;origin=[round(s[k]+v['grid_offset'][i]) for i,k in enumerate(('x','y','z'))]
        relative=tuple(cell[i]-origin[i] for i in range(3));v['grid'][grid_index(*relative)]=1
        s['ticks']+=2;p.act(s,v,m)
        self.assertEqual(p.canopy_block_count,1)

    def test_large_fall_or_unknown_below_is_rejected(self):
        p,s,v,m=recorded();floor=math.floor(s['y']);cell=(math.floor(s['x']),floor-1,math.floor(s['z']))
        origin=[round(s[k]+v['grid_offset'][i]) for i,k in enumerate(('x','y','z'))]
        for y in (floor-2,floor-3):v['grid'][grid_index(cell[0]-origin[0],y-origin[1],cell[2]-origin[2])]=1
        self.assertFalse(p.safe_canopy_descent(s,v,cell))
        v['grid'][grid_index(cell[0]-origin[0],floor-2-origin[1],cell[2]-origin[2])]=0
        self.assertFalse(p.safe_canopy_descent(s,v,cell))

    def test_water_lava_and_unstable_landing_are_rejected(self):
        for code in (7,8,9):
            p,s,v,m=recorded();floor=math.floor(s['y']);cell=(math.floor(s['x']),floor-1,math.floor(s['z']))
            origin=[round(s[k]+v['grid_offset'][i]) for i,k in enumerate(('x','y','z'))]
            v['grid'][grid_index(cell[0]-origin[0],floor-2-origin[1],cell[2]-origin[2])]=code
            self.assertFalse(p.safe_canopy_descent(s,v,cell))

    def test_look_down_does_not_itself_remove_blocks(self):
        p,s,v,m=recorded();initial=v['grid'].copy();a=p.act(s,v,m)
        self.assertEqual(a,'look_down');np.testing.assert_array_equal(v['grid'],initial)

    def test_native_obstruction_prevents_leaf_mining(self):
        p,s,v,m=recorded();s['pitch']=90
        v['ray']=dict(hit='block',type='stone',distance=.1)
        self.assertEqual(p.act(s,v,m),'noop');self.assertEqual(p.audit['event'],'canopy_wait_crosshair')

    def test_trunk_below_foliage_uses_normal_pickup_policy(self):
        p,s,v,m=recorded();floor=math.floor(s['y']);origin=[round(s[k]+v['grid_offset'][i]) for i,k in enumerate(('x','y','z'))]
        cell=(math.floor(s['x']),floor-1,math.floor(s['z']))
        v['grid'][grid_index(cell[0]-origin[0],cell[1]-origin[1],cell[2]-origin[2])]=2
        v['logs']=np.vstack([v['logs'],np.asarray(cell)+.5-np.asarray([s[k] for k in ('x','y','z')])])
        v['ray']=None;s['pitch']=90
        p.canopy_active=True;p.canopy_started=s['ticks'];p.canopy_progress=s['ticks']
        self.assertEqual(p.act(s,v,m),'noop')
        self.assertEqual(p.audit['event'],'canopy_trunk_acquired');self.assertFalse(p.canopy_active)
        self.assertEqual(p.column,(cell[0],cell[2]));self.assertTrue(p.canopy_harvest)

    def test_ordinary_ground_does_not_start_recovery(self):
        s,v=scene();p=VisibleTreePolicy();p.phase='reposition';p.canopy_since=-1000
        self.assertIsNone(p.canopy_descent(s,v,SimpleNamespace(last_macro='forward')))
        self.assertFalse(p.canopy_active)

    def test_no_progress_is_bounded_and_reset_has_no_old_recovery(self):
        p,s,v,m=recorded();p.act(s,v,m);s['ticks']+=96
        p.act(s,v,m);self.assertEqual(p.audit['event'],'canopy_descent_timeout');self.assertFalse(p.canopy_active)
        q=VisibleTreePolicy();self.assertIsNone(q.canopy_since);self.assertFalse(q.canopy_active)

if __name__=='__main__':unittest.main()
