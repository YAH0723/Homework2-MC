from pathlib import Path
import json, math, hashlib, numpy as np
from PIL import Image
d=Path(__file__).resolve().parent
p=d/"run/000-survive_day-86243"
html=(d/"NARRATED.html").read_text()
data=json.loads(html.split("const data = ",1)[1].split(";\n",1)[0])
book={key:i for key,_,_,i,_ in data['bookmarks']}
ep,=data['episodes']
n=len(ep['rows'])
print("Decisions",n)
replay=[]
for j in range(n+1):
    with np.load(p/'raw'/f'{j:06d}.npz') as save:
        replay.append(save['pov'])
replay=np.stack(replay)
assert len(replay)==n+1
for size in (128,64):
    paths=ep["image"][str(size)]
    assert len(paths)==math.ceil((n+1)/64)
    for i,path in enumerate(paths):
        arr=np.asarray(Image.open(d/path))
        assert arr.shape==(8*size,8*size,3)
        start=64*i
        frames=replay[start:start+64]
        block=arr.reshape(8,size,8,size,3).transpose(0,2,1,3,4).reshape(64,size,size,3)[:len(frames)]
        if size==128:assert np.array_equal(block,frames)
        else:
            from scripts.export_route3 import downsample
            assert np.array_equal(block,np.stack([downsample(x) for x in frames]))
    print('Verified',size,len(paths),'sheets',len(replay),'frames')
rows=[json.loads(line) for line in (p/'trace.jsonl').open()]
assert all(r['after']['ticks']==s['before']['ticks'] for r,s in zip(rows,rows[1:]))
assert all(r["legal"] and r["executed"]==r["proposal"] for r in rows)
assert len(rows)==n and not rows[-1]['done']
assert len(json.loads(html.split('const words = ',1)[1].split(';\n',1)[0]))==n
for key in ("stock","placed","packed","hunt","loot","wet","wet2","wet3","dry","seal","end"):
    i=book[key]
    print(key,i, rows[i]["before"]["ticks"],rows[i]["executed"])
print("PASS")
