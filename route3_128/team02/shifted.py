"""Batch 02 only. Preflight observations never enter Pilot or the BC data."""
import hashlib, math, json, time
from pathlib import Path
import numpy as np
from collect import Pilot, store
from gate_rules import reasons
from mc_rl.privileged import ANIMALS, observed_entity_name
from survive_day.constants import EVAL_SEEDS

DIRS=[(68,0),(48,48),(0,68),(-48,48),(-68,0),(-48,-48),(0,-68),(48,-48)]
SAFE={'grass','dirt','stone','sand','sandstone','hardened_clay','stained_hardened_clay','snow','gravel','mycelium'}
LOW,HIGH=-48,32

def position(obs):
    return [float(np.asarray(obs['location_stats'][k]).item()) for k in ('xpos','ypos','zpos')]

def separation(a,b):
    return round(math.hypot(a[0]-b[0],a[2]-b[2]),3)

def candidates(seed,origin,grids):
    # A fixed order, independent of task, scores and nearest resources.
    order=sorted(range(len(DIRS)),key=lambda i:hashlib.sha256(f'team02:{seed}:{i}'.encode()).digest())
    for i in order:
        dx,dz=DIRS[i]
        volume=np.asarray(grids['site'+str(i)],dtype=object).reshape(HIGH-LOW+1,9,9)
        for r2,b,a in sorted((a*a+b*b,b,a) for a in range(-3,4) for b in range(-3,4)):
            x,z=4+a,4+b
            top=np.flatnonzero(volume[:,z,x]!='air')
            if not len(top):continue
            y=int(top[-1])
            if y<1 or y+3>=len(volume) or volume[y,z,x] not in SAFE:continue
            patch=volume[y-1:y+4,z-1:z+2,x-1:x+2]
            if not all(c in SAFE or c=='air' for c in patch.flat):continue
            if any(c!='air' for c in patch[2:].flat):continue
            if any(c not in SAFE for c in patch[0].flat):continue
            target=[math.floor(origin[0])+dx+a+.5,math.floor(origin[1])+LOW+y+1,math.floor(origin[2])+dz+b+.5]
            if 64<=separation(origin,target)<=74 and 2<=target[1]<252:
                yield target
                break

def survey_xml(mode):
    if mode=='sites':
        grids=''.join(f'<Grid name="site{i}"><min x="{x-4}" y="{LOW}" z="{z-4}"/><max x="{x+4}" y="{HIGH}" z="{z+4}"/></Grid>' for i,(x,z) in enumerate(DIRS))
    else:
        grids=('<Grid name="land" projectDown="true"><min x="-80" y="-160" z="-80"/>'
               '<max x="80" y="25" z="80"/></Grid><Grid name="local">'
               '<min x="-28" y="-15" z="-28"/><max x="28" y="9" z="28"/></Grid>')
    return '<ObservationFromGrid>'+grids+'</ObservationFromGrid>'

def resources(raw,origin):
    from scipy.ndimage import label, binary_propagation, binary_dilation
    top=np.asarray(raw['land'],dtype=object).reshape(161,161)
    local=np.asarray(raw['local'],dtype=object).reshape(25,57,57)
    has=lambda a,s: np.isin(a,s.split())
    blocked=has(top,'water flowing_water lava flowing_lava ice packed_ice frosted_ice waterlily')
    ids,_=label(~blocked)
    z,x=np.ogrid[-80:81,-80:81]
    d=x*x+z*z
    land=(ids==ids[80,80])&(ids>0)
    sub=np.s_[52:109,52:109]
    wood=has(local,'log log2')&land[sub][None]
    animals=0
    for e in raw.get('fauna',[]):
        if observed_entity_name(e) in ANIMALS:
            dx,dz=[math.floor(e[k])-math.floor(origin[i]) for i,k in [(0,'x'),(2,'z')]]
            if dx**2+dz**2<=4096 and land[80+dz,80+dx]:animals+=1
    air=local=='air'
    sky=np.zeros_like(air);sky[-1]=air[-1]
    outside=binary_propagation(sky,mask=air)
    rock=has(top,'stone coal_ore')&land&(d<=4096)
    rock[sub]|=(has(local,'stone coal_ore')&binary_dilation(outside)).any(axis=0)&land[sub]
    return dict(land=int(land.sum()),sides=sum(int(b.sum()>=8) for b in (land[0],land[-1],land[:,0],land[:,-1])),
                near=round(100*land[d<=256].mean(),1),stems=int((wood.sum(0)>=2).sum()),
                logs=int(wood.sum()),animals=animals,rock=int(rock.sum()))

def safe_feet(local):
    cells=np.asarray(local,dtype=object).reshape(25,57,57)
    return cells[14,28,28] in SAFE and np.all(cells[15:18,28,28]=='air')

def same(one,two):
    return len(one)==len(two)==3 and all(abs(a-b)<0.1 for a,b in zip(one,two))

def configure(base,mode,target=None):
    # The instance is a private TrainingSpec created by make_training_env.
    from minerl.herobraine.hero.handlers.agent.start import AgentStartPlacement
    spec=base.env.task
    if not hasattr(spec,'team02_hooks'):
        spec.team02_hooks=(spec.create_agent_start,spec.create_observables)
    start,observables=spec.team02_hooks
    def placement():
        return start()+[AgentStartPlacement(*target,yaw=0,pitch=0)]
    spec.create_agent_start=placement if target is not None else start
    if mode=='record':
        spec.create_observables=observables
        return
    raw={}
    def measure():
        obs=observables()
        grid=next(h for h in obs if h.to_string()=='priv_grid')
        grid.xml_template=lambda:survey_xml(mode)
        def save(info):
            raw.update(info)
            return grid.space.no_op()
        grid.from_hero=save
        fauna=next(h for h in obs if h.to_string()=='priv_entities')
        fauna.xml_template=lambda:'<ObservationFromNearbyEntities><Range name="fauna" xrange="64" yrange="32" zrange="64"/></ObservationFromNearbyEntities>'
        return obs
    spec.create_observables=measure
    return raw

def verify_spawn(info,job):
    assert info['seed']==job['seed'] and info['task']==job['task']
    if job['split']=='val':
        assert info['mode']=='natural_validation' and info['attempts']==[] and info['scans']==0
    if info['mode']=='shifted':
        assert job['split']=='train' and same(info['target'],info['actual'])
        assert 64<=separation(info['reference'],info['actual'])<=74
        assert info['attempts'][-1]['site']==info['target'] and not info['attempts'][-1]['rejected']
        assert not reasons(info['attempts'][-1]['resources'],job['task'])
    else:
        assert info['mode']==('natural_validation' if job['split']=='val' else 'natural_fallback')
        assert info['target'] is None
    assert info['training_enabled'] is False

class BatchPilot(Pilot):
    def prepare(self,job,path):
        self.job,self.sidecar=job,Path(path)/'spawn.json'
    def reset(self,task=None,seed=0):
        j=self.job
        assert j['seed']==seed and seed not in EVAL_SEEDS and j['task']==task
        assert (j['split']=='val')==(seed%20==1)
        self._ensure_base(seed)
        base=self.base
        target=None
        start=time.monotonic()
        data=dict(seed=seed,task=task,split=j['split'],training_enabled=False,
                  scans=0,attempts=[],mode='natural_validation' if j['split']=='val' else 'natural_fallback')
        if j['split']=='train':
            base.set_starting_food(None)
            raw=configure(base,'sites')
            origin=position(base.reset())
            data.update(reference=origin,scans=1)
            if not all('site'+str(i) in raw for i in range(8)):raise RuntimeError('站点测量不完整')
            sites=list(candidates(seed,origin,raw))
            data['safe_sites']=len(sites)
            store(self.sidecar,data)
            for site in sites[:3]:
                raw=configure(base,'resources',site)
                actual=position(base.reset())
                data['scans']+=1
                if not same(actual,site): raise RuntimeError(('指定坐标和实测不符',site,actual))
                stats=resources(raw,actual)
                bad=reasons(stats,task)
                if not safe_feet(raw['local']):bad.append('落点支撑或净空不足')
                data['attempts'].append(dict(site=site,actual=actual,resources=stats,rejected=bad))
                store(self.sidecar,data)
                print('预筛',seed,site,stats,bad,flush=True)
                if not bad:
                    target=site;data['mode']='shifted';break
        configure(base,'record',target)
        obs=super().reset(task,seed)
        actual=[float(self.state[k]) for k in 'xyz']
        data.update(actual=actual,target=target,reset_seconds=round(time.monotonic()-start,2))
        if 'reference' in data:data['distance']=separation(data['reference'],actual)
        store(self.sidecar,data)
        verify_spawn(data,j)
        print('实际开局',seed,data['mode'],actual,data.get('distance'),flush=True)
        return obs
