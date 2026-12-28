"""Causal features. The only externally supplied values are H1 pre-decision observations and RGB."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parent
H1=ROOT.parent/'V8-H1'
P=H1/'planner'
NAMES=['explore','wood','tools','hunt','find_wall','mine','coal_torch','resupply','shelter','workshop']
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')

def texture(pov):
    """Measure neutral, green, blue and pink evidence in fixed screen regions."""
    out=[]
    for i in range(0,len(pov),128):
        img=pov[i:i+128].astype(np.int16)
        r,g,b=img.transpose(3,0,1,2)
        neutral=(np.maximum(r,np.maximum(g,b))-np.minimum(r,np.minimum(g,b)))<17
        stone=neutral&(g>22)&(g<174)
        leaf=(g>r+6)&(g>b+8)&(g>23)
        water=(b>78)&(b>r+34)&(b>g+26)&(g<164)
        pink=(r>g*1.27)&(r>100)&(b>57)&(g>38)&(b>g*.81)
        dirt=(r>g+8)&(g>b+3)&(r<174)
        def area(a,y=56,x=56,w=16,h=16):return a[:,y:y+h,x:x+w].mean((1,2))
        vals=[area(stone),area(neutral),area(dirt),area(leaf),area(g),
              area(stone,40,40,48,48),area(stone,47,8,112,30),area(stone,78,40,48,32),
              area(leaf,4,8,112,42),area(leaf,75,36,56,40),area(water,58,29,70,48),
              area(pink,23,10,108,74),area(pink,38,44,40,48),area(neutral&(g>153),24,12,104,70),
              area(leaf,38,24,80,48),area(dirt,75,36,56,40),area(g,40,36,56,52)]
        out.append(np.stack(vals,1).astype('f'))
    return np.concatenate(out)

def features(x,rgb):
    # At most 128 prior observations. Make the batch and single-step path identical.
    assert x.shape[1]==618 and len(x)==len(rgb)
    n=len(x);idx=np.arange(n)
    def lag(z,k=1):return z[np.maximum(0,idx-k)]
    def mean(z,k):
        pref=np.vstack((np.zeros((1,z.shape[1])),np.cumsum(z,axis=0,dtype=np.float64)))
        a=np.maximum(idx+1-k,0)
        return (pref[1:]-pref[a])/(idx+1-a)[:,None]
    def age(z):
        return np.minimum(128,idx[:,None]-np.maximum.accumulate(np.where(z,idx[:,None],-512),0))
    bag=np.rint(np.expm1(x[:,np.r_[18:29,29:33,61:67]]*3)).astype('f')
    meat=bag[:,11:].sum(1)
    inv=np.column_stack([bag[:,:11],meat])
    gain=inv-lag(inv)
    action=x[:,67:100]
    flow=x[:,100:104]
    last=np.where(action.sum(1)>0,action.argmax(1),-1)
    steps=x[:,11]*24000
    pitch=x[:,8]*90
    direction=np.arctan2(x[:,16],x[:,17])
    d=(direction-lag(direction)+np.pi)%(2*np.pi)-np.pi
    dist=flow[:,0]*2
    motion=np.column_stack([-np.sin(direction)*dist,np.cos(direction)*dist,dist,d,abs(d),pitch-lag(pitch),abs(pitch-lag(pitch))])
    heat=x[:,278:305].reshape(n,3,9)
    peaks=heat.max(2)
    loc=x[:,305:317].reshape(n,4,3)
    depth=loc[:,3]*3/np.maximum(.001,loc[:,0])
    ore=x[:,317:335].reshape(n,9,2)
    vision=np.column_stack((peaks,depth,abs(loc[:,1]),abs(loc[:,2]),ore[:,4],ore.max(1),rgb))
    key_actions=action[:,[1,2,3,6,7,8,9,10,11,12,14,15,19,20,21,22,23,26,27]]
    hist=np.column_stack([key_actions,x[:,33:36],motion,peaks,depth[:,0],rgb[:,[0,8,9,11]],x[:,[7,8]]])
    dt=steps-lag(steps)
    extra=np.column_stack((steps,dt,abs(pitch),pitch-lag(pitch),x[:,9]-lag(x[:,9]),abs(np.sin(direction*2)),
            last,lag(last),lag(last,2),lag(last,3),np.sum(abs(gain),1),inv,gain,
            age(key_actions>0),age(gain>0),age(gain<0),age(x[:,33:36]>0)))
    blocks=[x[:,:16],x[:,33:42],x[:,[55,57]],x[:,215:245],x[:,260:277],extra,vision,vision-lag(vision)]
    for k in [4,14,48,90]:
        h=mean(hist,k)
        v=h[:,22:25]
        blocks.extend([h,np.hypot(v[:,0],v[:,1])[:,None],(steps-lag(steps,k))[:,None],
                       (inv-lag(inv,k))[:,[0,4,5,7,11]]])
    # Rounding also stabilizes histogram splits across batched and streaming inference.
    return np.round(np.column_stack(blocks).astype(np.float32),4)

def load_features(j):
    from temporal import temporal
    uid=j['uid'];source=H1/j['split']/uid
    assert read(source/'result.json')['seed']==j['seed']
    path=P/'cache'/(uid+'.npz')
    with np.load(path,allow_pickle=False) as f:
        assert str(f['key'])==sha(P/'encode.py')+sha(source/'result.json')
        x=f['x']
    directory=ROOT/'texture';directory.mkdir(exist_ok=True)
    raw=directory/(uid+'.npy')
    if not raw.exists():
        with np.load(source/'public.npz',allow_pickle=False) as f:r=texture(f['pov'][:-1])
        np.save(raw,r)
    r=np.load(raw,allow_pickle=False)
    with np.load(ROOT/'cues'/(uid+'.npz'),allow_pickle=False) as c:
        return np.column_stack([features(x,r),temporal(x,c['pose'],c['v'])])

if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    jobs=read(H1/'train.json')
    assert len(jobs)==30 and all(j['split']=='train' for j in jobs)
    def prepare(j):
        z=load_features(j)
        assert len(z)==j['decisions'] and np.isfinite(z).all()
        return z.shape
    with ThreadPoolExecutor(max_workers=3) as ex:print(list(ex.map(prepare,jobs)))
