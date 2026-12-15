"""Real r2 failures. Camera replay verifies choices, not Minecraft physical results."""
import json,math,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from mc_rl.visible_tree import VisibleTreePolicy,direct_corridor
from mc_rl.macros import expand
ROOT=Path(__file__).with_name('wood_r2_fixtures')

def recorded(row):
    with np.load(ROOT/f'7504_{row}.npz') as f:
        s=json.loads(str(f['state_json']));ctx=json.loads(str(f['expert_before_json']))
        v=dict(grid=f['grid'].copy(),grid_offset=f['grid_offset'].copy(),logs=f['logs'].copy(),entities=json.loads(str(f['entities_json'])),ray=json.loads(str(f['ray_json'])))
    old=ctx['visible_tree'];p=VisibleTreePolicy();p.column=tuple(old['column']);p.target=old['target'];p.phase='chop'
    p.remember_tree(s,v);p.tree_blocks=set(map(tuple,old['tree_blocks']));p.work_remaining=set(p.observed_logs(s,v))&p.tree_blocks
    p.last_chop_point=p.target;p.last_trunk_attack=s['ticks']
    return p,s,v,SimpleNamespace(**ctx['memory'])

def turn(state,action):
    for n in expand(action,state,2):
        if 'camera' in n:
            state['pitch']+=float(n['camera'][0])*2
            state['yaw']+=float(n['camera'][1])*2
    state['yaw']=(state['yaw']+180)%360-180
    state['ticks']+=2

class TestPickupConfirmation(unittest.TestCase):
    def test_four_real_failed_routes_start_approaching(self):
        for row in (441,858,993,1057):
            with self.subTest(row=row):
                p,s,v,m=recorded(row)
                point=[s[k]+v['entities'][0][key] for k,key in zip(('x','y','z'),('dx','dy','dz'))]
                self.assertFalse(direct_corridor(s,v,point,.35,True)['clear'])
                for _ in range(35):
                    a=p.act(s,v,m)
                    self.assertNotEqual(p.phase,'scan')
                    if a in ('forward','forward_jump'):break
                    turn(s,a);m.last_macro=a
                self.assertIn(a,('forward','forward_jump'))
                self.assertIsNotNone(p.pickup_goal)
                self.assertTrue(direct_corridor(s,v,p.pickup_waypoint,0.,True)['clear'])

    def test_disappearing_entity_does_not_confirm_inventory(self):
        p,s,v,m=recorded(993);p.act(s,v,m);oldpoint=p.pickup_target[:]
        v['entities']=[]
        for _ in range(6):
            s['ticks']+=2;p.act(s,v,m)
            self.assertNotEqual(p.audit.get('event'),'pickup_inventory_confirmed')
            self.assertEqual(p.pickup_goal,1)
        self.assertEqual(p.pickup_target,oldpoint)

    def test_backpack_increment_confirms_and_releases_target(self):
        p,s,v,m=recorded(441);p.act(s,v,m);s['log']=1;s['ticks']+=2
        self.assertEqual(p.act(s,v,m),'noop')
        self.assertEqual(p.audit['event'],'pickup_inventory_confirmed')
        self.assertEqual(p.audit['actual_logs'],1)
        self.assertIsNone(p.pickup_goal);self.assertIsNone(p.pickup_target)

    def test_broken_block_without_entity_retains_collection_obligation(self):
        p,s,v,m=recorded(441);v['entities']=[]
        key=(273,65,297);p.watch_attack(dict(s,log=0),[k+.5 for k in key])
        self.assertEqual(p.world_code(s,v,[k+.5 for k in key]),1)
        p.check_attacked_blocks(s,v)
        self.assertEqual(p.pickup_goal,1)
        for _ in range(6):s['ticks']+=2;p.act(s,v,m)
        self.assertEqual(p.pickup_goal,1);self.assertNotEqual(p.phase,'scan')

    def test_entity_before_grid_update_does_not_double_required_count(self):
        p,s,v,m=recorded(441);p.act(s,v,m)
        p.watch_attack(dict(s,log=0),[273.5,65.5,297.5])
        p.check_attacked_blocks(s,v);self.assertEqual(p.pickup_goal,1)
        p.check_attacked_blocks(s,v);self.assertEqual(p.pickup_goal,1)

    def test_two_destroyed_blocks_require_two_backpack_units(self):
        p,s,v,m=recorded(441)
        p.watch_attack(s,[273.5,65.5,297.5])
        p.check_attacked_blocks(s,v)
        p.watch_attack(s,[273.5,66.5,297.5])
        with patch.object(p,'world_code',return_value=1):p.check_attacked_blocks(s,v)
        self.assertEqual(p.pickup_goal,2)
        s['log']=1;p.collect_drop(s,v,m)
        self.assertEqual(p.pickup_goal,2)
        s['log']=2;p.collect_drop(s,v,m)
        self.assertEqual(p.audit['event'],'pickup_inventory_confirmed')

    def test_same_block_repeated_chops_preserve_pre_break_inventory(self):
        p,s,v,m=recorded(441)
        p.watch_attack(s,[273.5,65.5,297.5]);s['log']=1
        p.watch_attack(s,[273.5,65.5,297.5]);p.check_attacked_blocks(s,v)
        self.assertEqual(p.pickup_goal,1)
        p.collect_drop(s,v,m);self.assertIsNone(p.pickup_goal)

    def test_timeout_reports_failure_without_marking_collection(self):
        p,s,v,m=recorded(441);p.act(s,v,m);v['entities']=[];s['ticks']=p.pickup_deadline
        p.act(s,v,m)
        self.assertEqual(p.audit['event'],'pickup_failed')
        self.assertEqual(p.audit['expected_logs'],1);self.assertEqual(p.audit['actual_logs'],0)

    def test_blocked_straight_segment_uses_safe_side_route(self):
        p,s,v,m=recorded(993);p.begin_pickup(s,[s['x'],s['y'],s['z']+3],0)
        def corridor(state,priv,point,*args,**kwargs):
            return dict(clear=abs(point[0]-state['x'])>.3,jump=False)
        with patch('mc_rl.visible_tree.direct_corridor',side_effect=corridor):
            waypoint,route=p.pickup_route(s,v,p.pickup_target)
            self.assertIsNotNone(waypoint);self.assertGreater(abs(waypoint[0]-s['x']),.3)
            self.assertTrue(route['clear'])

    def test_no_safe_route_is_explicit_finite_failure(self):
        p,s,v,m=recorded(993);p.act(s,v,m)
        with patch('mc_rl.visible_tree.direct_corridor',return_value=dict(clear=False)),patch.object(p,'path_obstacle',return_value=None):
            for _ in range(3):s['ticks']+=2;p.act(s,v,m)
        self.assertEqual(p.audit['event'],'pickup_failed')
        self.assertEqual(p.audit['reason'],'pickup_no_safe_local_route')
        self.assertEqual(p.audit['actual_logs'],0)

    def test_inventory_gain_is_emitted_before_tenth_decision(self):
        import io,tempfile
        from contextlib import redirect_stdout
        from tests.test_route3_capture import Synthetic128
        from scripts.collect_route3 import NativeEnv,archive
        class GainOnce(Synthetic128):
            def _tick(self,action,first):
                super()._tick(action,first)
                self.inv['log']=1
        env=NativeEnv(lambda seed:GainOnce(seed=seed,action_repeat=2),record=True,pov_size=128,
                      action_count=47,action_repeat=2)
        output=io.StringIO()
        try:
            with tempfile.TemporaryDirectory() as d,redirect_stdout(output):
                archive(dict(task='wood',seed=8109,steps=2,split='train',goal_logs=1),env,Path(d)/'ep',
                        teacher_options=dict(visual_first=True))
        finally:env.close()
        events=[json.loads(l) for l in output.getvalue().splitlines() if l.startswith('{')]
        gain=next(e for e in events if e.get('event')=='inventory_gain')
        self.assertEqual(gain['decisions'],1);self.assertEqual(gain['before'],0)
        self.assertEqual(gain['logs'],1);self.assertEqual(gain['delta'],1)
        self.assertEqual(events[-1]['episode']['collected']['log'],1)

if __name__=='__main__':unittest.main()
