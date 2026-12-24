"""Rebuild the BC image cache from extracted group archives. Does not train."""
import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np
from check import ROOT, digest

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('out', type=Path, help='A new directory with 16 GiB free')
    p.add_argument('--index-only', action='store_true', help='Check file names and exact demo hashes only')
    args = p.parse_args()
    if not __debug__ or not args.raw.is_dir():
        raise ValueError('Expected an extracted raw data directory and enabled assertions')
    rows={r['uid']:r for r in csv.DictReader(open(ROOT/'episodes.csv',encoding='utf-8-sig'))}
    wanted={r['sha']:key for key,r in rows.items()}
    assert len(wanted)==len(rows)==480
    files={}
    for demo in args.raw.rglob('demo.npz'):
        uid=wanted.get(digest(demo))
        if uid:
            files[uid]=demo
    if len(files)!=480:
        raise ValueError('Missing or different demo.npz files for '+', '.join(sorted(set(rows)-set(files))))
    print('Matched 480 demo hashes')
    if args.index_only:
        return
    if shutil.disk_usage(args.out.parent).free < 16*1024**3:
        raise ValueError('Prepare at least 16 GiB of free space')
    args.out.mkdir(exist_ok=False)
    idx=json.loads((ROOT/'index.json').read_text())
    for part in ('val','train'):
        x=np.load(ROOT/(part+'.npz'),allow_pickle=False)
        ix,labels,groups,vec=(x[k] for k in ['index','labels','groups','vec'])
        n=0
        with (args.out/(part+'.rgb')).open('xb') as f:
            for item in idx:
                if item['split']!=part:
                    continue
                uid=item['uid']
                a,b=item['a'],item['b']
                steps=ix[a:b]-int(rows[uid]['start'])
                assert a==n and (steps>=0).all() and len(steps)==int(rows[uid]['clean'])
                with np.load(files[uid],allow_pickle=False) as raw:
                    assert np.array_equal(raw['labels'][steps],labels[a:b])
                    assert np.array_equal(raw['groups'][steps],groups[a:b])
                    assert np.allclose(raw['vec'][steps],vec[a:b,:67],atol=1e-5)
                    rgb=raw['pov'][steps]
                    assert rgb.shape==(b-a,128,128,3) and rgb.dtype==np.uint8
                    rgb.tofile(f)
                n=b
        assert n==len(ix) and f.closed and (args.out/(part+'.rgb')).stat().st_size==n*49152
        print(part,n)
    (args.out/'READY').write_text('verified')

if __name__=='__main__':
    main()
