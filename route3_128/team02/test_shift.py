"""No Minecraft required. Run from the team's batch02.sh test mode."""
import unittest
from types import SimpleNamespace
import xml.etree.ElementTree as ET
from unittest.mock import patch
import numpy as np
from shifted import candidates, separation, configure, same, resources, safe_feet, verify_spawn, DIRS, LOW, HIGH
from mc_rl.privileged import make_training_env
from survive_day.survive_specs import SurviveDayEnvSpec

class Test(unittest.TestCase):
    def test_hooks(self):
        fake=SimpleNamespace(env=SimpleNamespace())
        def make(spec):
            fake.env.task=spec
            return fake.env
        with patch.object(SurviveDayEnvSpec,'make',make),patch('survive_day.wrappers.SurviveDayWrapper',return_value=fake):
            base=make_training_env(346983915,resolution=(128,128),privileged=True)
        spec=base.env.task
        def xml(mode,point=None):
            configure(base,mode,point)
            spec.reset()
            doc=spec.to_xml()
            ET.fromstring(doc)
            return doc
        a=xml('sites')
        self.assertIn('name="site7"',a)
        self.assertNotIn('<Placement',a)
        b=xml('resources',[71.5,63,18.5])
        self.assertIn('name="land"',b)
        self.assertIn('<Placement',b)
        base.set_starting_food((18,0))
        c=xml('record',[71.5,63,18.5])
        self.assertTrue(all(i in c for i in ['<StartingFood','<Placement','priv_grid','priv_entities']))
        self.assertNotIn('name="site',c)
        base.set_starting_food(None)
        d=xml('record')
        self.assertNotIn('<Placement',d)
        self.assertNotIn('<StartingFood',d)
        self.assertNotIn('fauna',d)
    def test_safety(self):
        block=np.full((HIGH-LOW+1,9,9),'air',object)
        block[:-LOW]='grass'
        g={'site'+str(i):block for i in range(8)}
        origin=[-15.5,70,-10.5]
        def choices():return list(candidates(1000,origin,g))
        a=choices()
        self.assertEqual(len(a),8)
        self.assertEqual(choices(),a)
        self.assertTrue(all(64<=separation(pt,origin)<=74 and pt[1]==70 for pt in a))
        for hazard in ['water','lava','leaves','cactus','log','air','fire']:
            block[-LOW-1]=hazard
            if hazard=='air':block[:]='air'
            self.assertFalse(choices())
    def test_screen(self):
        a=np.full((25,57,57),'air',object)
        a[:15]='dirt'
        top=np.full((161,161),'grass',object)
        a[15:19,12,20:23]='log'
        a[14,21,18:24]='stone'
        row=resources({'land':top,'local':a},[.5,70,.5])
        self.assertEqual((row['logs'],row['rock'],row['land']),(12,6,25921))
        self.assertTrue(safe_feet(a))
        a[15,28,28]='lava'
        self.assertFalse(safe_feet(a))
    def test_reject(self):
        self.assertFalse(same([1,1,1],[1,7,1]))
        with self.assertRaises(AssertionError):
            verify_spawn(dict(seed=1,task='wood',mode='shifted'),dict(seed=1,task='wood',split='val'))
if __name__=='__main__':unittest.main()
