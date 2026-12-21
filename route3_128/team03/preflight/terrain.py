"""Use surface connectivity and minimum resources only. No teacher scores or trajectories."""
from pathlib import Path
import csv,json,os,math,io,time,hashlib
import numpy as np
from scipy.ndimage import label,binary_dilation,binary_propagation
from scipy.optimize import linear_sum_assignment
R=80
L=28
tasks='explore wood craft tools hunt eat shelter torch nightfall survive_day'.split()
names=dict(zip(tasks,'探索 采木 合成 工具 狩猎 进食 庇护 火把 入夜 全天生存'.split()))
def read(name):return json.loads(Path(name).read_text())
def table(name):
    with open(name,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def atom(path,txt):
    p=Path(path)
    t=p.with_name('.'+p.name+str(os.getpid())+'.tmp')
    t.write_text(txt,encoding='utf-8')
    t.replace(p)
def write(path,obj):atom(path,json.dumps(obj,ensure_ascii=False,indent=1))
def make_csv(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return '\ufeff'+f.getvalue()
def stats(p):
    with np.load(p,allow_pickle=False) as f:
        v=f['names'];top=f['top'];local=f['local'];orig=f['origin']
        seed=int(f['seed']);assert p.stem==str(seed)
        assert top.shape==(161,161) and local.shape==(25,57,57)
        assert len(v)>1 and np.isfinite(orig).all()
        grids=lambda a,labels:np.isin(a,np.flatnonzero(np.isin(v,labels.split())))
        blocked=grids(top,'water flowing_water lava flowing_lava ice packed_ice frosted_ice waterlily')
        ids,_=label(~blocked)
        z,x=np.ogrid[-R:R+1,-R:R+1]
        dis2=x*x+z*z
        start=int(ids[R,R])
        if not start:
            near=np.where(~blocked,dis2,100000)
            if near.min()<=6**2:start=int(ids.ravel()[near.argmin()])
        land=(ids==start)&(ids>0)
        edges=[int(a.sum()) for a in (land[0],land[-1],land[:,0],land[:,-1])]
        close=land[R-L:R+L+1,R-L:R+L+1]
        wood=grids(local,'log log2')&close[None,:,:]
        logs=int(wood.sum());stems=int((wood.sum(axis=0)>=2).sum())
        beasts=0
        for a in f['animals']:
            dx,dy,dz=np.floor(a).astype(int)-np.floor(orig).astype(int)
            if dx**2+dz**2<=64**2 and land[R+dz,R+dx]:beasts+=1
        topstone=grids(top,'stone coal_ore')&land&(dis2<=64**2)
        air=grids(local,'air')
        # Air connected to the top of the sampled volume. Exclude sealed underground stone.
        source=np.zeros_like(air);source[-1]=air[-1]
        outer=binary_propagation(source,mask=air)
        exposed=grids(local,'stone coal_ore') & binary_dilation(outer) & close[None,:,:]
        stone=topstone.copy()
        stone[R-L:R+L+1,R-L:R+L+1]|=exposed.any(axis=0)
        return dict(seed=seed,land=int(land.sum()),sides=sum(b>=8 for b in edges),
            water=round(100*grids(top,'water flowing_water').mean(),1),
            near=round(100*land[dis2<=16**2].mean(),1),logs=logs,stems=stems,
            animals=beasts,rock=int(stone.sum()),seconds=float(f['seconds']),noops=int(f['ticks']))
