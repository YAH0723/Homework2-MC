"""Train a single direct policy, using OOF predictions for all 30 training worlds."""
import json,sys,hashlib,time
from pathlib import Path
from features12 import *
ROOT=Path(__file__).resolve().parent
H1=ROOT.parent/'V8-H1';H2=ROOT.parent/'V8-H2'
sys.path[:0]=[str(H2),str(H2/'lib')]
import lightgbm as lgb
from fusion import blend,prior,loads
from forest_array import Forest,export
def read(p):return json.loads(p.read_text(encoding='utf8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf8')
def dataset(split):
    a=prior(loads(H2/('full_oof.npz' if split=='train' else 'final/predictions.npz')))
    p,b=blend(a,read(H2/'final/freeze.json')['settings'])
    if split=='val':assert np.allclose(p,a['prob'])
    seq=[]
    for j in read(H1/(split+'.json')):
        uid=j['uid'];ix=a['map_id']==int(uid[-2:])
        x=np.load(H1/'planner/cache'/(uid+'.npz'))['x']
        with np.load(H2/'cues'/(uid+'.npz')) as f:v,pos=f['v'],f['pose']
        w=np.load(ROOT.parent/'V8-H9/side'/(uid+'.npy'))[:,0]
        y=a['y'][ix].astype(int);dense=a['dense'][ix].astype(bool)
        assert len(x)==len(y)==len(v)==len(w)==j['decisions']
        assert not (y[dense]==7).any()
        with (H1/split/uid/'steps.jsonl').open(encoding='utf8') as f:
            for i,l in enumerate(f):
                if y[i]!=5:continue
                e=json.loads(l)['teacher']
                if e['source']=='ground' or e['reason'] in ('mine_stairs','center_stair'):y[i]=7
        t=np.rint(x[:,11]*24000).astype(int)
        z=build(x,v,pos,p[ix],b[ix],w)
        for i in [0,10,len(y)//2,len(y)-1]:
            sl=slice(max(0,i-WINDOW+1),i+1)
            assert np.allclose(z[i],build(x[sl],v[sl],pos[sl],p[ix][sl],b[ix][sl],w[sl])[-1],atol=.00011)
        seq.append(dict(uid=uid,z=z,y=y,dense=dense,t=t,switch=a['c'][ix].astype(bool),p=p[ix]))
    return seq
def evaluate(data,head):
    stats=[];cm=np.zeros((10,10),int)
    for d in data:
        pred=head(d['z']).argmax(1);sel=d['dense'];y=d['y']
        np.add.at(cm,(y[sel],pred[sel]),1)
        def first(i):
            a=d['t'][pred==i];return int(a[0]) if len(a) else None
        stats.append(dict(uid=d['uid'],first={k:first(i) for i,k in enumerate(TASKS)},counts=np.bincount(pred,minlength=10).tolist(),
            changes=int((pred[1:]!=pred[:-1]).sum()),correct=int((pred[sel]==y[sel]).sum()),n=int(sel.sum()),
            switch_hits=int(((pred==y)&d['switch']&sel).sum()),switch_n=int((d['switch']&sel).sum())))
    return dict(episodes=stats,confusion=cm.tolist(),n=int(cm.sum()),correct=int(cm.trace()),accuracy=float(cm.trace()/cm.sum()),
        switch_hits=sum(v['switch_hits'] for v in stats),switch_n=sum(v['switch_n'] for v in stats))
if __name__=='__main__':
    seeds={s:[j['seed'] for j in read(H1/(s+'.json'))] for s in ['train','val']}
    allmaps=set(seeds['train']+seeds['val'])
    assert len(allmaps)==40 and len(seeds['train'])==30 and not allmaps.intersection({11,23,47,83,149,211,307,401,503,607})
    tr=dataset('train')
    X,Y,S=[np.concatenate([d[key][d['dense']] for d in tr]) for key in ('z','y','switch')]
    count=np.bincount(Y,minlength=10)
    print('fit',X.shape,count,flush=True)
    assert count.min()>0 and np.isfinite(X).all()
    weight=((count.max()/count[Y])**.32)*(1+1.5*S)
    params=dict(objective='multiclass',num_class=10,num_leaves=21,max_depth=6,learning_rate=.068,min_data_in_leaf=12,
        feature_fraction=.82,bagging_freq=1,bagging_fraction=.92,lambda_l2=.9,num_threads=5,verbosity=-1,
        deterministic=True,force_col_wise=True,seed=120)
    model=lgb.train(params,lgb.Dataset(X,label=Y,weight=weight),num_boost_round=95)
    dest=ROOT/'tasks.npz'
    assert not dest.exists()
    np.savez_compressed(dest,**export(model))
    forest=Forest(dest)
    err=float(np.max(abs(model.predict(X[::7],num_threads=3)-forest(X[::7]))))
    assert err<1.e-5,err
    print('exported',err,flush=True)
    result=dict(params=params,rounds=95,labels=TASKS,seeds=seeds,train_count=count.tolist(),sha256=digest(dest),
        features=digest(ROOT/'features12.py'),train_code=digest(Path(__file__)),export_error=err,val=evaluate(dataset('val'),forest))
    save(ROOT/'offline.json',result)
    print(result['val']['accuracy'],result['val']['switch_hits'],result['val']['switch_n'])
