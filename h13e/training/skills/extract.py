from freeze import *
from features13 import *
rows={};stats={}
for split in ['train','val']:
    for name in ACT:rows[split+name]=[]
    for index,j in enumerate(read(h1/(split+'.json'))):
        folder=h1/split/j['uid']
        assert j['split']==split
        with np.load(folder/'public.npz') as z:imgs=z['pov']
        last=None;g=Ground();prev=''
        for l in (folder/'steps.jsonl').open(encoding='utf8'):
            r=json.loads(l);t=r['teacher'];why=t['reason'];op=t['macro'];s=r['before'];i=r['i']
            g.observe(s,prev);prev=op
            n=None
            if why in ('mine_stairs','mine_drift'):n='mine'
            elif why in ('dry_check','dry_align','dry_move','dry_turn'):n='site'
            elif why.startswith('camp_') and why[5:] in ACT['shaft']:n='shaft';op=why[5:]
            if n!=last:ctx=Context()
            last=n
            if n is None:continue
            assert op in ACT[n] and imgs[i].shape==(128,128,3)
            x=g.vector(s) if n=='site' else ctx.inputs(n,s,imgs[i],why=='mine_stairs')
            rows[split+n].append([index,i,ACT[n].index(op),*x])
            ctx.update(s,op)
    print(split,[len(rows[split+k]) for k in ACT],flush=True)
np.savez(here/'data.npz',**{k:np.asarray(v,dtype='f') for k,v in rows.items()})
save(here/'data.json',dict(sha=sha(here/'data.npz'),counts={k:len(v) for k,v in rows.items()}))
