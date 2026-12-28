"""Inference-only NumPy representation of the numeric LightGBM trees."""
import numpy as np
def export(model):
    dump=model.dump_model()
    k=dump['num_tree_per_iteration']
    assert not dump['average_output']
    trees=[]
    for it in dump['tree_info']:
        nodes=[]
        def walk(d):
            i=len(nodes)
            nodes.append(None)
            if 'leaf_value' in d:
                nodes[i]=(0,0.,i,i,float(d['leaf_value']))
            else:
                assert d['decision_type']=='<='
                left=walk(d['left_child']);right=walk(d['right_child'])
                nodes[i]=(d['split_feature'],float(d['threshold']),left,right,0.)
            return i
        walk(it['tree_structure'])
        trees.append(nodes)
    n=max(map(len,trees))
    full=np.zeros((len(trees),n,5))
    for i,t in enumerate(trees):full[i,:len(t)]=t
    return dict(cols=full[:,:,0].astype('i'),thresholds=full[:,:,1],
                left=full[:,:,2].astype('i'),right=full[:,:,3].astype('i'),
                val=full[:,:,4],classes=np.array(k))
class Forest:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            self.cols,self.th,self.l,self.r,self.val,self.k=[f[k] for k in ['cols','thresholds','left','right','val','classes']]
        self.k=int(self.k)
        self.trees=np.arange(len(self.cols))
    def __call__(self,x):
        assert np.isfinite(x).all()
        out=[]
        for i in range(0,len(x),96):
            a=x[i:i+96]
            rows=np.arange(len(a))[:,None]
            pos=np.zeros((len(a),len(self.cols)),np.int32)
            for _ in range(6):
                ix=(self.trees,pos)
                pos=np.where(a[rows,self.cols[ix]]<=self.th[ix],self.l[ix],self.r[ix])
            z=self.val[self.trees,pos].reshape(len(a),-1,self.k).sum(axis=1)
            if self.k==1:out.append(1./(1.+np.exp(-z[:,0])))
            else:
                ex=np.exp(z-z.max(axis=1,keepdims=True))
                out.append(ex/ex.sum(axis=1,keepdims=True))
        return np.concatenate(out)
