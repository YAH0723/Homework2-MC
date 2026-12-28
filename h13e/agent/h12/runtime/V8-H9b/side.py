"""Recompute student-visible evidence only on the archived demonstration splits."""
import sys
from pathlib import Path
HERE9=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE9.parent/'V8-H8'))
from policy8 import *
from landmarks import coal_view
from ore_track import Evidence,direction
from cues import Sensors
def prepare(uid):
    torch.set_num_threads(1)
    job9=job(uid)
    dest=HERE9/'side'/(uid+'.npy')
    if dest.exists():return
    global sensor
    if sensor is None:sensor=Sensors()
    x=np.load(P/'cache'/(uid+'.npz'))['x']
    pos=np.load(H2/'cues'/(uid+'.npz'))['pose']
    frames=np.load(H1/job9['split']/uid/'public.npz')['pov'][:-1]
    assert len(x)==len(pos)==len(frames)
    out=np.zeros((len(x),4),'f')
    with torch.inference_mode():
        for i in np.flatnonzero((x[:,22]>0)&(x[:,11]<.47)&(x[:,27]==0)):
            q=coal_view(sensor.ore,frames[i])
            if q:out[i]=q
    np.save(dest,out)
    print(uid,int((out[:,0]>0).sum()),flush=True)
sensor=None
if __name__=='__main__':
    import multiprocessing as mp
    (HERE9/'side').mkdir(exist_ok=True)
    jobs=[j['uid'] for split in ('train','val') for j in read(H1/(split+'.json'))]
    with mp.get_context('fork').Pool(4) as pool:pool.map(prepare,jobs,chunksize=1)
