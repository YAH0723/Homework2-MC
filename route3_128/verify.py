"""From any working directory: python route3_128/verify.py. No game or model updates."""
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'src'))

import numpy as np
from mc_rl.features import task_of_vectors
from mc_rl.imitation import load_demos
from mc_rl.macros import MACROS
from mc_rl.tasks import TASK_INDEX, TASKS
from survive_day.constants import EVAL_SEEDS


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def verify():
    if not __debug__:
        raise RuntimeError("验证时请关闭 Python 优化模式")
    for fn in ('candidate.sha256', 'PROTECTED.sha256'):
        for row in (BASE / fn).read_text(encoding='utf-8').splitlines():
            sha, name = row.split(None, 1)
            assert digest(BASE / name) == sha, name
    assert len(MACROS) == 33
    samples = BASE / 'evidence/samples'
    manifest = read(samples / 'manifest.json')
    assert len(manifest) == 10 and {a['task'] for a in manifest} == {t.name for t in TASKS}
    files = []
    for a in manifest:
        p = samples / a['filename']
        assert digest(p) == a['sha256'] and a['seed'] not in EVAL_SEEDS
        with np.load(p, allow_pickle=False) as z:
            assert len(z['labels']) == a['last_step'] - a['first_step'] + 1
            assert (task_of_vectors(z['vec']) == TASK_INDEX[a['task']]).all()
            assert (z['groups'] == a['seed']).all()
            assert a['first_step'] <= a['event_step'] <= a['last_step']
        files.append(str(p))
    data = load_demos(files)
    n = len(data['labels'])
    assert data['pov'].shape == (n, 128, 128, 3)
    assert data['mask'].shape == (n, 33) and data['vec'].shape == (n, 67)
    assert np.isfinite(data['vec']).all()
    assert data['mask'][np.arange(n), data['labels']].all()
    history = BASE / 'evidence/history/episodes.csv'
    with history.open(encoding='utf-8-sig') as f:
        history_rows = list(csv.DictReader(f))
    assert len(history_rows) == 50 and sum(int(a['达标']) for a in history_rows) == 31
    batch = BASE / 'evidence/batch'
    maps = [j['seed'] for j in read(batch / 'maps.json')]
    assert len(set(maps)) == 5 and not set(maps).intersection(EVAL_SEEDS)
    results = read(batch / 'results.json')
    assert len(results['results']) == results['completed']
    for i, row in enumerate(results['results']):
        assert maps[i] == row['seed']
        d = batch / str(row['seed'])
        checked = read(d / 'checked.json')
        assert checked['verified'] and row['day'] == checked['success']
        with gzip.open(d / 'decisions.jsonl.gz', 'rb') as f:
            log = f.read()
        sha = read(d / 'original-sha256.json')['decisions.jsonl']
        assert hashlib.sha256(log).hexdigest() == sha
        trace = [json.loads(line) for line in log.splitlines()]
        assert len(trace) == row['steps'] == checked['steps']
        assert trace[-1]['ticks'] == row['ticks'] == read(d / 'summary.json')['ticks']
        assert all(q['step'] == k and q['action'] in MACROS for k, q in enumerate(trace, 1))
        assert all((BASE / 'evidence/clips' / name).is_file() for name in row['clips'].values())
    print('源码一致，已加载 %d 个任务共 %d 条示例，已核对 %d/5 局日志。' % (
        len(manifest), n, results['completed']))


if __name__ == '__main__':
    verify()
