"""Recorded post-descent enclosure. Synthetic clearance/movement never implies real game success."""
import json,math,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from mc_rl.visible_tree import VisibleTreePolicy,cast_grid,direct_corridor,direction_from_angles
from mc_rl.macros import expand,action_mask,MACROS
from mc_rl.privileged import grid_index
from tests.test_visible_tree import scene

def recorded(row=310):
    with np.load(Path(__file__).with_name('foliage_fixtures')/f'7526_{row}.npz') as p:
        s=json.loads(str(p['state_json']));ctx=json.loads(str(p['expert_before_json']))
        v=dict(grid=p['grid'].copy(),grid_offset=p['grid_offset'].copy(),logs=p['logs'].copy(),
               entities=json.loads(str(p['entities_json'])),ray=json.loads(str(p['ray_json'])))
    policy=VisibleTreePolicy();policy.phase='reposition'
    return policy,s,v,SimpleNamespace(**ctx['memory'])

def turn(s,a):
    for x in expand(a,s,2):
        if 'camera' in x:s['pitch']+=float(x['camera'][0])*2;s['yaw']+=float(x['camera'][1])*2
    s['yaw']=(s['yaw']+180)%360-180;s['ticks']+=2

class TestFoliageEscape(unittest.TestCase):
    def test_real_landing_starts_escape_instead_of_another_full_scan(self):
        p,s,v,m=recorded(172);p.canopy_active=True;p.canopy_started=240;p.canopy_progress=s['ticks']
        p.act(s,v,m)
        self.assertEqual(p.audit['event'],'canopy_ground_reached')
        self.assertTrue(p.foliage_escape.active)
        s['ticks']+=2;v['ray']=None;p.act(s,v,m)
        self.assertEqual(p.audit['phase'],'foliage_escape')
        self.assertNotEqual(p.audit.get('event'),'no_visible_reachable_tree')

    def test_old_terminal_scene_now_plans_clearance(self):
        p,s,v,m=recorded();self.assertEqual(p.choose_land_heading(s,v),(None,0.))
        a=p.act(s,v,m)
        self.assertFalse(p.finished);self.assertTrue(p.foliage_escape.active)
        self.assertEqual(p.audit['event'],'foliage_clear_aim')
        self.assertNotEqual(a,'scan_right')

    def test_planning_does_not_change_the_actual_grid(self):
        p,s,v,m=recorded();before=v['grid'].copy()
        self.assertIsNotNone(p.foliage_escape.plan(s,v))
        np.testing.assert_array_equal(before,v['grid'])

    def test_recovery_aims_at_actual_leaf_before_short_mining(self):
        p,s,v,m=recorded();v['ray']=None
        for _ in range(40):
            a=p.act(s,v,m)
            if a=='mine_hold':break
            turn(s,a);m.last_macro=a
        self.assertEqual(a,'mine_hold');self.assertEqual(cast_grid(s,v, max_distance=4)['code'],3)
        self.assertTrue(action_mask(s)[MACROS.index(a)])
        self.assertEqual(len(expand(a,s,2)),1)

    def test_clearance_and_observed_movement_end_recovery(self):
        p,s,v,m=recorded(172);p.foliage_escape.start(s);start=np.asarray([s[k] for k in ('x','y','z')])
        origin=start+v['grid_offset'];worldlogs=v['logs']+start;cleared=[]
        for _ in range(180):
            v['ray']=None;a=p.act(s,v,m)
            if p.audit.get('event')=='foliage_exit_observed':break
            if a=='mine_hold':
                hit=cast_grid(s,v,max_distance=4);self.assertEqual(hit['code'],3)
                v['grid'][grid_index(*hit['cell'])]=1;cleared.append(hit['world'])
            if a in ('forward','forward_jump'):
                dx,_,dz=direction_from_angles(s['yaw'],0.)
                goal=(s['x']+.22*dx,s['y'],s['z']+.22*dz)
                route=direct_corridor(s,v,goal,0.,True);self.assertTrue(route['clear'])
                s['x'],s['z'],s['y']=goal[0],goal[2],route['end_height']
            turn(s,a);m.last_macro=a
            v['grid_offset']=origin-np.asarray([s[k] for k in ('x','y','z')])
            v['logs']=worldlogs-np.asarray([s[k] for k in ('x','y','z')])
        self.assertTrue(cleared);self.assertEqual(p.audit.get('event'),'foliage_exit_observed')
        self.assertGreaterEqual(math.hypot(s['x']-start[0],s['z']-start[2]),.7)
        self.assertFalse(p.foliage_escape.active)

    def test_clearing_one_of_two_body_blocks_does_not_allow_walking(self):
        p,s,v,m=recorded();v['ray']=None
        origin=[round(s[k]+v['grid_offset'][i]) for i,k in enumerate(('x','y','z'))]
        cell=(-198,75,237);v['grid'][grid_index(*(cell[i]-origin[i] for i in range(3)))]=3
        for _ in range(45):
            a=p.act(s,v,m)
            if a=='mine_hold':break
            turn(s,a);m.last_macro=a
        self.assertEqual(a,'mine_hold')
        hit=cast_grid(s,v,max_distance=4);v['grid'][grid_index(*hit['cell'])]=1
        s['ticks']+=2;m.last_macro=a
        a=p.act(s,v,m)
        self.assertNotIn(a,('forward','forward_jump'))
        self.assertNotEqual(p.audit.get('event'),'foliage_exit_observed')

    def test_ground_alone_is_not_success(self):
        p,s,v,m=recorded();p.foliage_escape.start(s)
        p.foliage_escape.act(p,s,v,m)
        self.assertTrue(p.foliage_escape.active)
        self.assertNotEqual(p.audit.get('event'),'foliage_exit_observed')

    def test_liquids_and_missing_support_cannot_be_removed_in_plan(self):
        for code in (1,7,8):
            p,s,v,m=recorded();geo=v['grid'].reshape(21,29,29)
            floor=math.floor(s['y']);oy=round(s['y']+v['grid_offset'][1])
            for y in range(21):
                if oy-12+y<floor:geo[y]=code
            self.assertIsNone(p.foliage_escape.plan(s,v))

    def test_solid_wall_does_not_become_a_clearable_leaf(self):
        p,s,v,m=recorded();v['grid'][v['grid']==3]=5
        self.assertIsNone(p.foliage_escape.plan(s,v))

    def test_nearer_native_solid_blocks_leaf_mining(self):
        p,s,v,m=recorded();v['ray']=None
        for _ in range(40):
            a=p.act(s,v,m)
            if a=='mine_hold':break
            turn(s,a);m.last_macro=a
        v['ray']=dict(hit='block',type='stone',distance=.1)
        a=p.act(s,v,m);self.assertEqual(a,'noop')
        self.assertEqual(p.audit['event'],'foliage_wait_crosshair')

    def test_camera_changes_do_not_refresh_progress_forever(self):
        p,s,v,m=recorded();p.act(s,v,m)
        s['ticks']=p.foliage_escape.progress+128;p.act(s,v,m)
        self.assertEqual(p.audit['event'],'foliage_escape_timeout');self.assertFalse(p.foliage_escape.active)

    def test_ordinary_open_ground_does_not_trigger_escape(self):
        s,v=scene();p=VisibleTreePolicy();p.act(s,v,SimpleNamespace(last_macro='noop'))
        self.assertFalse(p.foliage_escape.active)

    def test_reset_discards_escape_state(self):
        p,s,v,m=recorded();p.act(s,v,m);q=VisibleTreePolicy()
        self.assertFalse(q.foliage_escape.active);self.assertIsNone(q.foliage_escape.waypoint)

if __name__=='__main__':unittest.main()
