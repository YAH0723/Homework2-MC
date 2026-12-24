"""Offline FT02 preflight. No game, teacher, optimizer or network access."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from mc_rl.models import load_checkpoint, to_tensors
from mc_rl.macros import MACROS
from survive_day.constants import EVAL_SEEDS

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()

@torch.inference_mode()
def main():
    if not __debug__:
        raise RuntimeError('Run without -O')
    torch.set_num_threads(2)
    for row in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        sha, name = row.split('  ', 1)
        assert digest(ROOT/name) == sha, name
    h = json.loads((ROOT/'eval-freeze.json').read_text())
    assert digest(ROOT/'V7.pt') == h['V7']
    assert digest(ROOT/'BC.pt') == h['ALT'] and digest(ROOT/'dagger.pt') == h['D1']
    model, _ = load_checkpoint(ROOT/'V7.pt', 'cpu')
    model.eval()
    assert (model.pov_size, model.vec_dim, model.num_actions) == (128,245,33)
    sample = dict(np.load(ROOT/'example.npz', allow_pickle=False))
    obs = to_tensors(sample, 'cpu')
    z = model(obs)[0]
    assert np.allclose(z.numpy(), sample['logits'], rtol=1e-4, atol=2e-4)
    top = z.argmax(-1).numpy()
    assert np.array_equal(top, sample['action'])
    assert sample['mask'][np.arange(len(top)),top].all()
    groups = set()
    for pool, count in [('train',254527),('val',63473),('rv',112),('recovery',741)]:
        with np.load(ROOT/(pool+'.npz'),allow_pickle=False) as d:
            assert len(d['labels']) == count
            seeds=set(d['groups'])
            assert not seeds.intersection(EVAL_SEEDS) and not groups.intersection(seeds)
            groups.update(seeds)
    print('FT02 OK', h['V7'], model.config())
    print('Verified',len(top),'original greedy decisions:',[MACROS[i] for i in top])
    print('Verified offline pools; no Minecraft or training started.')

if __name__ == '__main__':
    main()
