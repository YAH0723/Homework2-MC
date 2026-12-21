"""Preflight only. No teacher, no labels, natural mission spawn."""
import csv, os, json, sys, time, math
from pathlib import Path
import numpy as np
from survive_day.constants import EVAL_SEEDS
from survive_day.survive_specs import SurviveDayEnvSpec,require_java8
from mc_rl.privileged import set_world_seed,observed_entity_name,ANIMALS
from minerl.herobraine.hero.handlers.translation import TranslationHandler
from minerl.herobraine.hero import spaces
R=80
L=28
lo,hi=-15,9
def table(name):
    with open(name,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,d):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(d,ensure_ascii=False,indent=1))
    os.replace(t,p)
def both(grid,local,ents,x,y,z):
    # Keep names and an index per block, only on the screening host.
    lists=grid+local
    lookup={k:i for i,k in enumerate(dict.fromkeys(lists))}
    data=np.fromiter(map(lookup.__getitem__,lists),dtype='uint16',count=len(lists))
    return dict(top=data[:len(grid)].reshape(2*R+1,2*R+1),
        local=data[len(grid):].reshape(hi-lo+1,2*L+1,2*L+1),
        names=np.array(list(lookup)),origin=np.array([x,y,z]),
        animals=np.array(ents,dtype=float).reshape(-1,3))
class Terrain(TranslationHandler):
    def __init__(self):
        super().__init__(spaces.Box(low=0,high=1,shape=(1,),dtype=np.int8))
    def to_string(self):return 'survey'
    def from_universal(self,x):return self.space.no_op()
    def xml_template(self):
        return (f'<ObservationFromGrid><Grid name="land" projectDown="true">'
                f'<min x="-{R}" y="-160" z="-{R}"/><max x="{R}" y="25" z="{R}"/></Grid>'
                f'<Grid name="logs"><min x="-{L}" y="{lo}" z="-{L}"/><max x="{L}" y="{hi}" z="{L}"/>'
                '</Grid></ObservationFromGrid>')
    def from_hero(self,info):
        grid=info.get('land',[]);local=info.get('logs',[])
        entities=info.get('fauna',[])
        spec.stats=(len(grid),len(local),len(entities),list(info.keys())[:25])
        if len(grid)==(2*R+1)**2 and len(local)==(2*L+1)**2*(hi-lo+1):
            ents=[[float(q[k]) for k in ('x','y','z')] for q in entities if observed_entity_name(q) in ANIMALS]
            pos=[info.get(a,info.get(b)) for a,b in [('xpos','XPos'),('ypos','YPos'),('zpos','ZPos')]]
            if all(v is not None for v in pos):
                spec.scan=both(grid,local,ents,*pos)
        return self.space.no_op()
class Fauna(TranslationHandler):
    def __init__(self):super().__init__(spaces.Box(low=0,high=1,shape=(1,),dtype=np.int8))
    def to_string(self):return 'fauna'
    def from_universal(self,x):return self.space.no_op()
    def from_hero(self,info):return self.space.no_op()
    def xml_template(self):return '<ObservationFromNearbyEntities><Range name="fauna" xrange="64" yrange="32" zrange="64"/></ObservationFromNearbyEntities>'
class Spec(SurviveDayEnvSpec):
    def create_observables(self):
        return super().create_observables()+[Terrain(),Fauna()]

def capture(seed):
    global spec,env
    assert 0<seed<2**31 and seed not in protected
    p=Path('raw')/(str(seed)+'.npz')
    if p.exists():return
    print(time.strftime('%T'),'RESET',seed,flush=True)
    write(Path('now.json'),dict(seed=seed,clock=time.time(),state='reset'))
    start=time.monotonic()
    if env is None:
        spec=Spec(seed,resolution=(128,128))
        env=spec.make()
    else:
        spec.world_seed=str(seed)
        assert set_world_seed(env,seed)
    spec.scan=None
    spec.stats=None
    obs=env.reset()
    ticks=0
    for k in range(3):
        if spec.scan is not None:break
        obs,*_=env.step(env.action_space.no_op());ticks+=1
    if spec.scan is None:raise ValueError(('未获得完整出生地观测',seed,spec.stats))
    s=spec.scan
    assert s['top'].shape==(161,161) and s['local'].shape==(25,57,57)
    dt=round(time.monotonic()-start,2)
    with p.with_suffix('.tmp').open('wb') as f: np.savez_compressed(f,seed=seed,**s,ticks=ticks,seconds=dt)
    os.replace(p.with_suffix('.tmp'),p)
    print(time.strftime('%T'),'SCANNED',seed,s['origin'],len(s['animals']),'animals',len(s['names']),'kinds',ticks,'noops',dt,'seconds',flush=True)
