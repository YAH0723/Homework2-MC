#!/usr/bin/env python3
"""Temporary synthetic fixtures test validation/resume; never real results."""
import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import baselines as b

REPO = None

def synthetic(kind='noop', seed=11):
    # Created only in TemporaryDirectory and never distributed as experiment evidence.
    row={'seed':seed,'survival_steps':23820,'survived_day':True,'completed_day':True,
         'life':20.0,'food':15.0,'wall_seconds':1.0,'safety_actions':0,'death_cause':None}
    return {'synthetic_test_fixture':True,'agent':kind,'env_kind':'minerl','action_repeat':1,
            'pov_size':64,'evaluation_protocol':'official_seeds','water_guard':False,
            'seeds':[seed],'episodes':[row]}

class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def put(self,obj):
        p=self.root/'fixture.json';b.write(p,obj);return p
    def accept(self,kind,seed):
        job=self.root/'raw'/kind/('seed_'+str(seed))
        result=job/'attempt_001/result.json';b.write(result,synthetic(kind,seed))
        b.write(job/'accepted.json',{'signature':'TEST','status':'complete','result':'attempt_001/result.json','sha256':b.digest(result)})
        return job,result
    def test_reject_mock_wrong_repeat_wrong_seed_and_overlay(self):
        for key,value in [('env_kind','mock'),('action_repeat',8),('pov_size',128),('water_guard',True),('seeds',[23])]:
            obj=synthetic();obj[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):b.validate_single(self.put(obj),'noop',11)
    def test_reject_partial_or_inconsistent_completion(self):
        for change in [{'survival_steps':0},{'completed_day':False},{'life':0.0}]:
            obj=synthetic();obj['episodes'][0].update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):b.validate_single(self.put(obj),'noop',11)
    def test_unaccepted_result_does_not_count(self):
        job=self.root/'raw/noop/seed_11';b.write(job/'attempt_001/result.json',synthetic())
        self.assertIsNone(b.accepted(job,'noop',11,'TEST'))
    def test_tampering_is_detected(self):
        job,result=self.accept('noop',11)
        obj=b.read(result);obj['episodes'][0]['food']=10;b.write(result,obj)
        with self.assertRaises(RuntimeError):b.accepted(job,'noop',11,'TEST')
    def test_resume_never_restarts_accepted_episode(self):
        self.accept('noop',11)
        with patch.object(b.subprocess,'Popen',side_effect=AssertionError('Must not rerun')):
            b.run_episode(REPO,self.root,'noop',11,'TEST',False,0)
    def test_all_thirty_required_and_original_median(self):
        for kind in b.KINDS:
            for seed in b.SEEDS:
                if (kind,seed)!=('random_macro',607):self.accept(kind,seed)
        self.assertIsNone(b.combine(REPO,self.root,'TEST'))
        self.assertFalse((self.root/'random_macro.json').exists())
        self.accept('random_macro',607)
        reports=b.combine(REPO,self.root,'TEST')
        self.assertEqual(set(reports),set(b.KINDS))
        for report in reports.values():
            self.assertEqual(len(report['episodes']),10)
            self.assertEqual(report['median_survival_steps'],23820.0)
        b.write(self.root/'manifest.json',{'protocol':{'source':{'repository':'TEMPORARY_SYNTHETIC_TEST_FIXTURE','commit':'TEST_ONLY'}}})
        b.artifacts(self.root,reports)
        self.assertTrue((self.root/'BASELINE_REPORT.md').is_file())
        self.assertTrue((self.root/'baseline_comparison.png').is_file())
        self.assertIn('30/30', (self.root/'BASELINE_REPORT.md').read_text())

class CourseBaselineTests(unittest.TestCase):
    def test_current_source_matches_review(self):
        self.assertEqual(b.source_check(REPO)['commit'],b.PIN)
    def test_daytime_scope_and_sequence(self):
        from mc_rl.agents import DaytimeScript
        from mc_rl.mock_env import MockSurviveEnv
        from mc_rl.features import snapshot
        env=MockSurviveEnv(seed=3,privileged=False)
        observation=env.reset();state=snapshot(observation)
        agent=DaytimeScript()
        state.update(sun=0.5,log=0,planks=0,stick=0,crafting_table=0)
        self.assertEqual(agent.choose(observation,state),'sneak')
        state.update(sun=1.0,log=1)
        self.assertEqual(agent.choose(observation,state),'craft_planks')
        state.update(log=0,planks=4)
        self.assertEqual(agent.choose(observation,state),'craft_stick')
        state.update(stick=4,planks=4)
        self.assertEqual(agent.choose(observation,state),'craft_table')
        state.update(crafting_table=1)
        self.assertEqual(agent.choose(observation,state),'sneak')
        env.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--repo',required=True)
    args=parser.parse_args();REPO=Path(args.repo).resolve();sys.path.insert(0,str(REPO))
    unittest.main(argv=[sys.argv[0]],verbosity=2)
