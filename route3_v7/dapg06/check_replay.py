"""Exercise frozen V7 plus the hunt controller on selected recorded observations."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

root = Path(__file__).resolve().parent
os.chdir(root)
sys.path[:0] = [str(root/'runtime'), str(root.parents[1])]
from forest import Skills
from student import I
from mc_rl.features import VECTOR_NAMES, VECTOR_INVENTORY_ITEMS, APPENDED_MEAT_ITEMS
from mc_rl.macros import student_mask, MACROS
from mc_rl.models import load_checkpoint, to_tensors
from mc_rl.task_env import as_batch

@torch.inference_mode()
def check():
    torch.set_num_threads(2)
    for name, digest in json.loads(Path('weights.json').read_text()).items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    model, _ = load_checkpoint('round3.pt', 'cpu')
    model.eval().requires_grad_(False)
    fields = [k for k, _ in VECTOR_NAMES] + list(VECTOR_INVENTORY_ITEMS) + list(APPENDED_MEAT_ITEMS)
    for version in ('DAPG04','DAPG05b'):
        data = np.load('fixtures/'+version+'.npz', allow_pickle=False)
        rows = json.loads(str(data['rows']))
        brain = Skills('survive_day', 11600)
        for (idx, row), frame in zip(rows.items(), data['frames']):
            i = int(idx)
            if version=='DAPG05b' and i==308:
                brain = Skills('survive_day',11600)
            s = dict.fromkeys(fields, 0.)
            s.update(dict(xp=0.,table_near=0.,stuck=0.,sealed=0.,air=300.))
            s.update(row['state'])
            brain.history = row['history']
            obs = dict(pov=frame,mask=student_mask(s))
            inp,bias,phase = brain.policy(obs,s)
            z,_ = model(to_tensors(as_batch([inp]), 'cpu'))
            op = MACROS[int((z*brain.scale+torch.as_tensor(bias)).argmax())]
            assert obs['mask'][I[op]] and inp['mask'][I[op]]
            print(version,i,brain.cue,brain.reason,op)
            if version=='DAPG04':
                if i==921:assert op=='equip_sword'
                if i in (931,936):assert op=='attack'
            elif i==292:
                assert brain.cue=='pink' and op=='equip_sword'
            elif i>=308:
                assert not brain.chasing and op!='attack'
    print('Replay checks passed. These are fixed observations, not a live game.')

if __name__=='__main__':
    check()
