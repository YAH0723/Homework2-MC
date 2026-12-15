"""Verify matched teacher exports and run untrained, read-only model forwards."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from mc_rl.imitation import load_demos
from mc_rl.models import ActorCritic, to_tensors
from mc_rl.macros import MACROS, LEGACY_COUNT, NUM_MACROS
from scripts.collect_route3 import sha, validate
from scripts.export_route3 import downsample


@torch.no_grad()
def check(folder, models):
    meta = json.loads((folder / 'index.json').read_text())
    job = meta['job']
    validate([job])
    count = meta.get('action_count', LEGACY_COUNT)
    if (count not in (LEGACY_COUNT,45,NUM_MACROS)
            or tuple(meta.get('action_names', MACROS[:count])) != MACROS[:count]
            or meta.get('repeat',8) != (8 if count == LEGACY_COUNT else 2)
            or meta.get('action_contract', 'legacy33') != {33:'legacy33',45:'visual45-fine1-v1',47:'visual47-scan3-v2'}[count]):
        raise ValueError('Unknown action contract')
    if (64,count) not in models:
        torch.manual_seed(0)
        models[64,count] = ActorCritic(67,count,pov_size=64,zero_level_mask=True).eval()
        models[128,count] = ActorCritic(67,count,pov_size=128,zero_level_mask=True).eval()
        models[128,count].load_state_dict(models[64,count].state_dict())
    if not meta['rows']:
        if meta['files'] or meta['row_ids']:
            raise ValueError('Inconsistent empty export')
        return job, 0
    data = {}
    for size in (64, 128):
        p = folder / f'demo-{size}.npz'
        if sha(p) != meta['files'][p.name]:
            raise ValueError(f'Hash mismatch {p}')
        with np.load(p) as f:
            np.testing.assert_array_equal(f['row_ids'], meta['row_ids'])
        x = data[size] = load_demos([p], action_count=count)
        n = meta['rows']
        if (x['pov'].shape != (n,size,size,3) or x['pov'].dtype != np.uint8
                or x['vec'].shape != (n,67) or x['mask'].shape != (n,count)
                or not np.all(x['groups'] == job['seed'])
                or not np.all((x['labels'] >= 0) & (x['labels'] < count))
                or not x['mask'][np.arange(n), x['labels']].all()):
            raise ValueError(f'Invalid samples in {p}')
        for i in range(0, n, 64):
            batch = to_tensors({k:v[i:i+64] for k,v in x.items()}, 'cpu')
            model = models[size,count]
            logits, value = model(batch)
            valid = model.policy_mask(batch)
            labels = torch.as_tensor(x['labels'][i:i+64],dtype=torch.long)
            if (logits.shape != valid.shape or not torch.isfinite(logits[valid]).all()
                    or not torch.isfinite(value).all()
                    or not valid.gather(1, labels[:,None]).all()
                    or not valid.gather(1, logits.argmax(1,keepdim=True)).all()):
                raise ValueError(f'Model compatibility failure {p}')
    for k in ('labels','groups','vec','mask'):
        np.testing.assert_array_equal(data[64][k],data[128][k])
    for small, large in zip(data[64]['pov'],data[128]['pov']):
        np.testing.assert_array_equal(small,downsample(large))
    return job, n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('exports', nargs='+', type=Path, help='One or more paired/ or reviewed/ directories')
    args = p.parse_args()
    models = {}
    jobs, counts = [], Counter()
    for root in args.exports:
        paths = sorted(root.glob('*/index.json'))
        if not paths:
            p.error(f'No exports in {root}')
        for path in paths:
            job, n = check(path.parent, models)
            jobs.append(job)
            counts[job['split']] += n
            print(path.parent, n)
    validate(jobs)
    print('Paired rows by split (including repeated runs):', dict(counts))


if __name__ == '__main__':
    main()
