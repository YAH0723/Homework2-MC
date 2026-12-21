"""Ephemeral mock data only. Never write test results into a live queue."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'runner')]
import board01
import team
from mc_rl.macros import MACROS, action_mask
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.privileged import GRID_CELLS, grid_index
from mc_rl.task_env import TaskEnv
from mc_rl.teachers import TEACHERS
from upgrade03 import effective, previous, transfer, version03


@pytest.mark.parametrize('task', ['nightfall', 'survive_day'])
@pytest.mark.parametrize('food,meat,held,expected', [
    (19,3,False,'equip_meat'), (19,3,True,'eat'),
    (18,3,False,'equip_meat'), (18,3,True,'eat'),
    (20,3,False,'sprint_jump'), (19,0,False,'sprint_jump')])
def test_food_plan(task, food, meat, held, expected):
    env = TaskEnv(team.make_base_factory('mock'), expert=team.Expert(seed=1000), pov_size=128)
    try:
        env.reset(task, 458710851)
        env.mem.ticks = 10176
        env.state.update(x=.5, z=.5, yaw=0, pitch=0, ticks=10176, life=17.499998, food=food,
                         meat=meat, beef=meat, hand='beef' if held else 'air',
                         torch=4, coal=0, stick=2, log=0, planks=0, wooden_sword=1, wooden_pickaxe=2)
        grid = np.ones(GRID_CELLS, dtype=np.int8)
        for i in range(-10,11):
            for j in range(-10,11):
                grid[grid_index(i,-1,j)] = 4
        env.priv = dict(grid=grid, entities=[], ray=None)
        env.expert.teacher.plan = 'prior-step'
        lab = env.expert_action()
        assert action_mask(env.state)[lab] and MACROS[lab] == env.expert.last_intent == expected
        assert type(env.expert.teacher) is TEACHERS[task]
        assert env.expert.teacher.plan and env.expert.teacher.plan != 'prior-step'
    finally:
        env.close()


class Mock128(MockSurviveEnv):
    def _pov(self):
        return super()._pov().repeat(2, axis=0).repeat(2, axis=1)


def test_resume_b(tmp_path, monkeypatch):
    old = tmp_path/'original'/'B'
    new = tmp_path/'results'/'B'
    old.mkdir(parents=True)
    new.parent.mkdir()
    jobs = team.roster('B')
    legacy = previous(jobs)
    team.store(old/'jobs.json', legacy)
    team.store(old/'version.json', version03(legacy))
    env = team.Pilot(lambda seed: Mock128(seed=seed, max_episode_steps=64),
                     expert=team.Expert(seed=1000), record=True, record_every=1, pov_size=128)
    try:
        for j in legacy[:4]:
            p = team.folder(old, j)
            team.capture(env, j, p)
            team.build(p)
            v = team.checked(p, write=True)
            team.annotate(p)
            team.store(p/'ready.json', dict(job=j, verified=True, valid=v['valid']))
    finally:
        env.close()
    partial = team.folder(old, legacy[4])
    partial.mkdir()
    (partial/'decisions.jsonl').write_text('interrupted')
    with pytest.raises(SystemExit):
        transfer(old, new, team.roster('C'), 4, team)
    with pytest.raises(SystemExit):
        transfer(old, new, jobs, 5, team)
    transfer(old, new, jobs, 4, team)
    assert not team.folder(new, jobs[4]).exists() and (partial/'decisions.jsonl').exists()
    assert team.read(new/'jobs.json') == legacy[:4]+jobs[4:]
    assert not team.read(team.folder(new, jobs[3])/'checked.json')['valid']
    with pytest.raises(SystemExit):
        transfer(old, new, jobs, 4, team)
    monkeypatch.chdir(new)
    board01.render('B', new, new, 'paused')
    assert (new/'PROGRESS.html').read_text().count('03 留用') == 4
    called = []
    class Stop(Exception):
        pass
    def first(env, job, p):
        called.append(job)
        raise Stop
    monkeypatch.setattr(team, 'capture', first)
    monkeypatch.setattr(team, 'make_base_factory', lambda *a, **k: None)
    team.run_team('pilot', 'B', jobs, new)
    with pytest.raises(Stop):
        team.run_team('rest', 'B', jobs, new)
    assert called == [jobs[4]] and jobs[4]['seed']==458710851
    assert jobs[4]['task']=='survive_day'
    (team.folder(new, jobs[0])/'demo.npz').write_bytes(b'changed')
    with pytest.raises(SystemExit):
        effective(new, jobs)
