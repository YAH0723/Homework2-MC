"""Optional RGB measurements. All detectors run independently of teacher choices."""
from signals import *
sys.path[:0]=[str(H1/'teacher'),str(H1/'teacher/runtime')]
import torch, mine, vision3
from hunt import find_target,bird,gray_risk
from terrain_guard import surfaces
from wall import isolated_gray,birch_face
from excavate import material
from ore import Ore

class Sensors:
    def __init__(self,animal=None,ore=None):
        self.rock=mine.load().eval()
        self.animal=animal if animal is not None else vision3.net()
        self.ore=ore if ore is not None else Ore()
        for m,name,ready in [(self.animal,'sight3.pt',animal),(self.ore,'ore.pt',ore)]:
            if ready is None:m.load_state_dict(torch.load(H1/'teacher'/name,map_location='cpu',weights_only=True))
            m.eval()

    @torch.inference_mode()
    def scan(self,rgb,pitch):
        f=torch.from_numpy(rgb.copy()).float().permute(0,3,1,2)/255
        a,b=self.animal(torch.cat((f,f.flip(3)))).chunk(2)
        z=(a+b.flip(3))*.5
        heat=z[:,0].sigmoid().numpy()
        depth=z[:,1].clamp(-.2,3).exp().numpy()
        rock=self.rock.block(self.rock.cnn(f[:,:,48:80,48:80].contiguous())).softmax(1).numpy()
        ore=self.ore(torch.from_numpy(rgb[:,56:72,56:72].copy())).softmax(1).numpy()
        result=[]
        for i,img in enumerate(rgb):
            ray=1.-.5*(rock[i,0]+ore[i,0])
            sight,count,center,kind=find_target(img,heat[i],depth[i],None,None)
            score,u,v,d=sight
            chicken=bird(img)
            cue=score if kind in ('pink','coat') else 0.
            stone,dirt,wood,leaves=material(img)
            a=bool(chicken)
            risk=gray_risk(img,sight) if kind=='coat' else False
            plant=isolated_gray(img) or birch_face(img) if ray>.65 else False
            result.append([cue,count,center,kind=='pink',kind=='coat',a,risk,abs(4*u-62),abs(4*v-62),d,
                          ray,ore[i,2],stone,dirt,wood,leaves,plant,*surfaces(img,pitch[i])])
        return np.array(result,dtype='f')

def init():
    global net
    torch.set_num_threads(1)
    net=Sensors()

def make(j):
    uid=j['uid'];p=H1/j['split']/uid
    q=ROOT/'cues'/(uid+'.npz')
    if q.exists():return uid
    xyz=[]
    with (p/'steps.jsonl').open() as f:
        for line in f:
            s=json.loads(line)['before']
            xyz.append((s['x'],s['y'],s['z'],s['pitch']))
    pose=np.asarray(xyz,np.float64)
    with np.load(p/'public.npz',allow_pickle=False) as z:
        rgb=z['pov'][:-1]
    # Process the whole sequence without phase gating. Consecutive identical pixels may share detections.
    same=np.zeros(len(rgb),bool)
    for i in range(1,len(rgb),64):
        m=min(i+64,len(rgb))
        same[i:m]=(rgb[i:m]==rgb[i-1:m-1]).all((1,2,3))&(pose[i:m,3]==pose[i-1:m-1,3])
    ids=np.flatnonzero(~same)
    out=[]
    for i in range(0,len(ids),20):
        sel=ids[i:i+20];out.append(net.scan(rgb[sel],pose[sel,3]))
    measurement=np.vstack(out)[(~same).cumsum()-1]
    assert len(measurement)==len(pose)==j['decisions']
    tmp=q.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez(f,pose=pose[:,:3],v=measurement)
    tmp.replace(q)
    print('extracted',uid,len(ids),flush=True)
    return uid

if __name__=='__main__':
    import multiprocessing as mp
    (ROOT/'cues').mkdir(exist_ok=True)
    jobs=read(H1/'train.json')
    assert all(j['split']=='train' for j in jobs)
    with mp.get_context('fork').Pool(5,initializer=init) as pool:pool.map(make,jobs,chunksize=1)
