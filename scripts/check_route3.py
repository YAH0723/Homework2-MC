"""Verify matched teacher exports and run untrained, read-only model forwards."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from mc_rl.imitation import load_demos
from mc_rl.features import vector_size
from mc_rl.macros import ACTION_SCHEMA, NUM_MACROS
from mc_rl.models import ActorCritic, to_tensors
from scripts.collect_route3 import sha, validate
from scripts.export_route3 import downsample


@torch.no_grad()
def check(folder, models):
    meta = json.loads((folder / 'index.json').read_text())
    job = meta['job']
    validate([job])
    if not meta['rows']:
        if meta['files'] or meta['row_ids']:
            raise ValueError('Inconsistent empty export')
        return job, 0
    width = meta.get('action_count', 33)
    dim = meta.get('vector_size', 67)
    if ((width, dim) not in ((33, 67), (33, vector_size()), (NUM_MACROS, vector_size()))
            or (width == NUM_MACROS and meta.get("action_schema") != ACTION_SCHEMA)):
        raise ValueError("Invalid export schema")
    data = {}
    for size in (64, 128):
        p = folder / f'demo-{size}.npz'
        if sha(p) != meta['files'][p.name]:
            raise ValueError(f'Hash mismatch {p}')
        with np.load(p) as f:
            np.testing.assert_array_equal(f['row_ids'], meta['row_ids'])
            if (f['mask'].shape != (meta['rows'], width) or f['vec'].shape != (meta['rows'], dim)
                    or (width == NUM_MACROS and str(f['action_schema']) != ACTION_SCHEMA)):
                raise ValueError("Raw data does not match declared schema")
        x = data[size] = load_demos([p], action_count=width)
        n = meta['rows']
        if (x['pov'].shape != (n,size,size,3) or x['pov'].dtype != np.uint8
                or x['vec'].shape != (n,vector_size()) or x['mask'].shape != (n,width)
                or not np.all(x['groups'] == job['seed'])
                or not np.all((x['labels'] >= 0) & (x['labels'] < width))
                or not x['mask'][np.arange(n), x['labels']].all()):
            raise ValueError(f'Invalid samples in {p}')
        for i in range(0, n, 64):
            batch = to_tensors({k:v[i:i+64] for k,v in x.items()}, 'cpu')
            model = models[width, size]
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
    torch.manual_seed(0)
    models = {(w,n):ActorCritic(vector_size(),w,pov_size=n,zero_level_mask=True).eval()
              for w in (33,NUM_MACROS) for n in (64,128)}
    for w in (33,NUM_MACROS):
        models[w,128].load_state_dict(models[w,64].state_dict())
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
