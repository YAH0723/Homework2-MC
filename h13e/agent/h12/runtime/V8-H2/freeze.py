"""Final fit on train only. Check that the NumPy export is equivalent to the booster."""
from train import *
from forest_array import export,Forest
from fusion import *
torch.set_num_threads(2)
out=ROOT/'final';out.mkdir(exist_ok=True)
assert not (out/'freeze.json').exists()
tr=jobs()
episodes=[data(j) for j in tr]
a=pack(episodes)
assert a['k'].sum()==6679
assert sha(P/'final/H1.pt')==read(P/'final/freeze.json')['checkpoint']
dev=read(ROOT/'selected.json')
for k,m in heads(episodes):
    path=out/(k+'.npz')
    np.savez_compressed(path,**export(m))
    sample=a['x'][::13]
    diff=np.abs(Forest(path)(sample)-m.predict(sample,num_threads=2)).max()
    print(k,'export max error',diff)
    assert diff<1e-6
paths=['train.py','freeze.py','runtime_h2.py','temporal.py','signals.py','cues.py','measure.py','fusion.py','forest_array.py','selected.json',
       '../V8-H1/planner/final/H1.pt','../V8-H1/planner/encode.py','../V8-H1/planner/net.py','../V8-H1/planner/context_features.py',
       '../V8-H1/train.json','../V8-H1/teacher.json']+['final/'+n+'.npz' for n in ['change','skill','destination']]
f=dict(when=time.strftime('%F %T'),settings=dev['settings'],seeds=[j['seed'] for j in tr],counts=np.bincount(a['y'],minlength=10).tolist(),
       maps=len(tr),candidates=int(a['k'].sum()),dense=len(a['y']),changes=int(a['c'].sum()),files={k:sha(ROOT/k) for k in paths})
write(out/'freeze.json',f)
print(f['when'],f['counts'],f['settings'])
