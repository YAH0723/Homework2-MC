"""Train new heads only on DAPG24 training maps. Refit H1 in each fold to avoid stacking leakage."""
from signals import *
sys.path.insert(0,str(P))
import torch
import lightgbm as lgb
from fit import fit,restore
from context_features import augment
import time
def data(j,keep_full=False):
    x=load_features(j)
    uid=j['uid']
    tags=read(P/'targets'/(uid+'.json'))
    y=np.array([t['skill'] for t in tags])
    c=np.array([t['switch'] for t in tags])
    k=np.array([t['keep'] for t in tags])
    dense=(y>=0)&np.array([t['exclude'] in ('','interval') for t in tags])
    assert len(x)==len(tags)==j['decisions'] and not np.any(k&~dense)
    with np.load(P/'cache'/(uid+'.npz'),allow_pickle=False) as f:
        xx=augment(torch.from_numpy(f['x']))
    ep=dict(x=xx,y=torch.tensor(np.where(k,y,-100)),c=torch.tensor(c),uid=uid,split=j['split'],seed=j['seed'])
    return dict(x=x,y=y,c=c,k=k,dense=dense,ep=ep)

def jobs():
    tr=read(H1/'train.json')
    assert sha(H1/'train.json')==read(P/'final/freeze.json')['train']
    assert len(tr)==len(set(j['seed'] for j in tr))==30 and all(j['split']=='train' for j in tr)
    return tr

def pack(episodes,all_rows=False):
    return {k:np.concatenate([e[k] if all_rows else e[k][e['dense']] for e in episodes]) for k in ['x','y','c','k','dense']}

def heads(episodes):
    assert all(e['ep']['split']=='train' for e in episodes)
    a=pack(episodes)
    x,y,ch,k=(a[q] for q in ['x','y','c','k'])
    assert not (y<0).any()
    counts=np.bincount(y,minlength=10)
    cls_weight=np.clip((len(y)/10/np.maximum(counts,1))**.35,.6,3.)
    pos=np.maximum(1.,(len(y)-ch.sum())/max(1,ch.sum()))
    for task in ['skill','change','destination']:
        binary=task=='change'
        use=ch if task=='destination' else np.ones(len(y),bool)
        params=dict(objective='binary' if binary else 'multiclass',learning_rate=.075,num_leaves=15,
                    min_data_in_leaf=16 if task!='destination' else 8,max_depth=6,feature_fraction=.72,
                    bagging_fraction=.90,bagging_freq=1,lambda_l2=1.3,max_bin=48,
                    deterministic=True,force_col_wise=True,num_threads=4,verbosity=-1,seed=212)
        if not binary:params['num_class']=10
        if task=='skill':
            weights=cls_weight[y]*np.where(ch,4.,np.where(k,1.,.2))
        elif binary:
            weights=np.where(ch,min(pos*.45,15.),np.where(k,1.,.38))
        else:weights=cls_weight[y]
        ds=lgb.Dataset(x[use],label=(ch if binary else y)[use].astype(np.int32),weight=weights[use])
        rounds={'change':108,'skill':75,'destination':55}[task]
        yield task,lgb.train(params,ds,num_boost_round=rounds)

@torch.inference_mode()
def predict_h1(net,episodes,all_rows=False):
    h=[];b=[]
    for e in episodes:
        z,c,_=net(e['ep']['x'][None])
        ix=slice(None) if all_rows else e['dense']
        h.append(z[0].softmax(1).numpy()[ix]);b.append(c[0].sigmoid().numpy()[ix])
    return dict(h1=np.concatenate(h),h1_change=np.concatenate(b))

def crossfit():
    tr=jobs()
    episodes=[data(j) for j in tr]
    results=[]
    for fold in range(3):
        train=[e for i,e in enumerate(episodes) if i%3!=fold]
        dev=[e for i,e in enumerate(episodes) if i%3==fold]
        assert not set(e['ep']['seed'] for e in train)&set(e['ep']['seed'] for e in dev)
        start=time.time()
        z=pack(dev,True)
        x=z.pop('x')
        print('fold',fold,'held out',len(dev),'dense',len(x),'kept',z['k'].sum(),flush=True)
        z['map_id']=np.concatenate([np.repeat(int(e['ep']['uid'][5:]),len(e['dense'])) for e in dev])
        for name,tree in heads(train):
            z[name]=tree.predict(x,num_threads=4)
            print(fold,name,round(time.time()-start,1),flush=True)
        net,_=fit([e['ep'] for e in train],'context',epochs=6,seed=724)
        z.update(predict_h1(net,dev,True))
        results.append(z)
        np.savez_compressed(ROOT/('fold%d.npz'%fold),**z)
        print('fold done',fold,round(time.time()-start,1),flush=True)
    merged={k:np.concatenate([r[k] for r in results]) for k in results[0]}
    assert merged['k'].sum()==6679 and merged['c'][merged['k']].sum()==707
    np.savez_compressed(ROOT/'full_oof.npz',**merged)
if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    crossfit()
