"""Offline probes only. Never start a new Minecraft instance."""
import json
import sys
from pathlib import Path
import pytest
root = Path(__file__).resolve().parent
sys.path[:0] = [str(root / 'src'), str(root / 'runner')]
import board01
import team
from capture_version import REFERENCE, batch, check_capture, digest


def test_frozen_source_and_rosters():
    assert check_capture() == team.ID == REFERENCE
    assert digest(team.HERE/'source.sha256')=='dbc9c7c19763d559561214ca44af39a7ea2eb083d1d654cfef93684d962a82b3'
    seeds = set()
    for m in 'ABC':
        jobs=team.roster(m)
        assert len(jobs)==30 and [j['round'] for j in jobs]==list(range(1,31))
        assert all(j['machine']==m and j['batch']==batch(m) and j['snapshot']==REFERENCE for j in jobs)
        seeds.update(j['seed'] for j in jobs)
    assert len(seeds)==90 and seeds.isdisjoint(team.EVAL_SEEDS)


@pytest.mark.parametrize('machine','ABC')
def test_queue_and_board(machine,tmp_path,monkeypatch):
    jobs=team.roster(machine)
    work=tmp_path/machine
    work.mkdir()
    monkeypatch.chdir(work)
    (work/'STOP_AFTER_MAP').touch()
    team.run_team('pilot',machine,jobs,work)
    assert json.loads((work/'jobs.json').read_text())==jobs
    assert not (work/'demo').exists()
    assert json.loads((work/'version.json').read_text())['snapshot']==REFERENCE
    board01.render(machine,work,work,'paused')
    page=(work/'PROGRESS.html').read_text()
    assert machine+' 组' in page and REFERENCE[:12] in page and page.count('待采集')==30
    assert all(str(j['seed']) in page for j in jobs)
    (work/'jobs.json').write_text('[]')
    with pytest.raises(SystemExit,match='旧版'):
        team.run_team('check',machine,jobs,work)
    assert (work/'jobs.json').read_text()=='[]'
