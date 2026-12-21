"""No Minecraft or changes to results. All test recordings stay in temporary directories."""
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import board03
import queue03 as q
import team
from mc_rl.mock_env import MockSurviveEnv


class TinyBase(MockSurviveEnv):
    def _pov(self):
        return super()._pov().repeat(2,axis=0).repeat(2,axis=1)


def factory(*args,**kw):
    return lambda seed:TinyBase(seed=seed,max_episode_steps=64)


class Release(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(os.chdir,os.getcwd())
        self.path=Path(self.tmp.name)
        self.group=q.groups()[0]
        self.run=self.path/self.group
        self.jobs=q.roster(self.group)

    def test_seeds(self):
        jobs=sum((q.roster(m) for m in q.groups()),[])
        self.assertEqual(len({j['seed'] for j in jobs}),100*len(q.groups()))
        self.assertEqual(sum(j['split']=='val' for j in jobs),22*len(q.groups()))
        self.assertTrue(all(j['spawn_policy']=='natural' and not j['training_enabled'] for j in jobs))

    def test_reject_mismatch(self):
        rows=q.table('PLAN.csv')
        attempts=q.table('screening.csv')
        draft=q.table('draft.csv')
        q.check_selection(rows,attempts,draft,set())
        with self.assertRaises(AssertionError):
            q.check_selection(rows,attempts,draft,{int(rows[0]['seed'])})
        bad=[dict(r,logs='0') for r in attempts]
        with self.assertRaises(AssertionError):q.check_selection(rows,bad,draft,set())
        rows[0]['split']='val'
        with self.assertRaises(AssertionError):q.check_selection(rows,attempts,draft,set())

    def test_previous_queue(self):
        self.run.mkdir()
        team.store(self.run/'jobs.json',team.roster(self.group))
        with self.assertRaises(AssertionError):q.execute(self.run,self.jobs,'check')

    def test_pause(self):
        self.run.mkdir()
        (self.run/'STOP_AFTER_MAP').touch()
        with patch.object(team,'make_base_factory',side_effect=AssertionError):
            q.execute(self.run,self.jobs,'all')
        self.assertFalse((self.run/'demo').exists())
        board03.render(self.group,self.run,self.run,'paused')
        self.assertEqual((self.run/'PROGRESS.html').read_text().count('待采集'),100)

    def test_resume_and_replay(self):
        interrupted=team.folder(self.run,self.jobs[0])
        self.run.mkdir()
        team.store(self.run/'jobs.json',self.jobs)
        team.store(self.run/'version.json',dict(batch=self.jobs[0]['batch'],teacher=q.TEACHER,
            manifest=self.jobs[0]['snapshot'],package=q.PARENT,resolution=128,macros=33,action_repeat=8,training_enabled=False))
        interrupted.mkdir(parents=True)
        (interrupted/'decisions.jsonl').write_text('partial')
        with patch.object(team,'make_base_factory',factory):
            q.execute(self.run,self.jobs,'pilot')
        self.assertEqual(len(list((self.run/'interrupted').glob('*/*/decisions.jsonl'))),1)
        records=q.inventory(self.run,self.jobs,True)
        self.assertEqual(len(records),4)
        self.assertFalse(records[-1]['valid'])
        self.assertEqual(len(team.read(self.run/'jobs.json')),100)
        board03.render(self.group,self.run,self.path/'mirror','pilot_done')
        page=(self.path/'mirror/PROGRESS.html').read_text()
        self.assertEqual(page.count('待采集'),96)
        self.assertIn('已核验 4/100',page)
        self.assertTrue((team.folder(self.path/'mirror',self.jobs[0])/'REVIEW.html').exists())
        with self.assertRaises(SystemExit):q.execute(self.run,self.jobs,'pack')
        seen=[]
        class Stop(Exception):pass
        def capture(env,j,p):
            seen.append(j)
            raise Stop
        with patch.object(team,'make_base_factory',factory),patch.object(team,'capture',capture):
            with self.assertRaises(Stop):q.execute(self.run,self.jobs,'all')
        self.assertEqual(seen,[self.jobs[4]])
        # Inspect pack layout in isolation, never bypass the CLI's full-count check.
        q.pack(self.run,self.jobs[:4])
        with q.tarfile.open(next(self.path.glob('*.tar'))) as tar:
            self.assertEqual(sum(s.endswith('/demo.npz') for s in tar.getnames()),4)
            self.assertFalse(any('interrupted' in s for s in tar.getnames()))

    def test_live_frame(self):
        self.run.mkdir()
        j=self.jobs[0]
        team.store(self.run/'status.json',dict(job=j))
        live=dict(seed=j['seed'],task=j['task'],step=3,ticks=24,frame='',seconds=5,
                  x=0,y=68,z=0,bag={k:0 for k in board03.items},phase='巡查',reason='看路',
                  action='forward',life=20,food=20,air=300,hand='air',sealed_after=False,torch_sealed=0)
        team.store(self.run/'now.json',live)
        board03.render(self.group,self.run,self.run,'running')
        self.assertIn('正在采集',(self.run/'PROGRESS.html').read_text())


if __name__=='__main__':
    unittest.main()
