from pathlib import Path
import json,sys,time,hashlib,torch,numpy as np
import os
root=Path(__file__).resolve().parent
os.chdir(root)
sys.path[:0]=[str(root/'runtime'),str(root.parents[1])]
from mc_rl.task_env import TaskEnv,make_base_factory,as_batch
from mc_rl.models import load_checkpoint,to_tensors
from mc_rl.tasks import sealed
from mc_rl import render
from survive_day.constants import EVAL_SEEDS
from minerl.env.malmo import InstanceManager
from student import MACROS
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
import argparse
args=argparse.ArgumentParser()
args.add_argument('--case',default='R09',choices=['R%02d'%i for i in range(1,11)])
args.add_argument('--lane',type=int,choices=(0,1),default=0)
opts=args.parse_args()
lane=opts.lane
from forest import Skills
InstanceManager.configure_malmo_base_port(9000+6000*lane)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,default=lambda x:x.item()))
weights='round3.pt'
for name,digest in json.loads(Path('weights.json').read_text()).items():
    assert sha(name)==digest,name
model,_=load_checkpoint(weights,'cpu');model.eval().requires_grad_(False)
jobs=json.loads(Path('random10/seeds.json').read_text())
j=next(item for item in jobs if item['id'].startswith(opts.case+'-'))
uid=j['id'];seed=j['seed']
assert seed not in EVAL_SEEDS and seed not in json.loads(Path('excluded_train_seeds.json').read_text())
p=Path('random10')/uid
p.mkdir(parents=True,exist_ok=True)
if (p/'result.json').exists():sys.exit(0)
assert not (p/'steps.jsonl').exists()
deadline=11600
meta=dict(uid=uid,seed=seed,rng=j['rng'],deadline=deadline,privileged=False,sha={s:sha(s) for s in ['student.py','mine.py','day.py','ore.py','round3.pt','mine.pt','ore.pt','sight3.pt','roof.npy']})
meta['sha']['supply.py']=sha('supply.py')
meta['sha']['reserve.py']=sha('reserve.py')
meta['sha']['probe.py']=sha('probe.py')
for file in ('joint.py','terrain_guard.py','forest.py','trees.py','trees.pt','landmarks.py','tracking.py','stem.py','hunt.py'):
    key=file
    meta['sha'][key]=sha(key)
write(p/'start.json',meta)
env=TaskEnv(make_base_factory('minerl',privileged=False,action_repeat=8,resolution=(128,128)),action_repeat=8,record=True,record_every=1,expert=None,pov_size=128)
@torch.inference_mode()
def play():
    brain=Skills('survive_day',deadline)
    obs=env.reset(task='survive_day',seed=seed)
    rng=torch.Generator().manual_seed(j['rng'])
    assert env.priv is None and env.mem.decisions==0
    with (p/'steps.jsonl').open('x',buffering=1) as f:
        for step in range(1,3101):
            s=env.state
            inp,bias,phase=brain.policy(obs,s)
            z,_=model(to_tensors(as_batch([inp]),'cpu'))
            a=int(torch.multinomial((z*brain.scale+torch.as_tensor(bias)).softmax(-1),1,generator=rng).item())
            m=MACROS[a]
            assert inp['mask'][a] and obs['mask'][a]
            if m in ('dig_down','seal_above'):assert s['ticks']>=deadline
            if m=='place_torch':assert brain.roof_verified
            obs,raw,done,info=env.step(a)
            b=env.state;brain.observe(s,b,m)
            assert info['macro']==m and env.priv is None
            row=dict(step=step,start=int(s['ticks']),ticks=int(b['ticks']),skill=phase,macro=m,
                sealed=bool(sealed(env.tracker)),roof_verified=brain.roof_verified,gap=brain.gap,depth=brain.depth,
                lamp=brain.day.lit,vision=brain.day.scan_note,brightness=round(float(obs['pov'].mean()),2),
                hazard=brain.danger,aim=brain.aim,placed=b['sealed'])
            row.update({k:b[k] for k in ['x','y','z','yaw','pitch','sky','light','life','food','air','hand','meat','dirt','cobblestone','coal','torch','log','planks','crafting_table','stick','wooden_pickaxe','wooden_sword']})
            row['trial']=getattr(brain,'trial',False)
            row['wet']=getattr(brain,'wet',False)
            row.update(cue=brain.cue,miss=brain.misses,center=brain.pink_center,xp=b["xp"],collect=brain.wood.pick_steps,lock=brain.wood.lock,swings=brain.hit_run,
                       pink=brain.pink,animal_fix=brain.animal_fix,tree=brain.tree,coal_view=brain.ore_target,targets=brain.mem.data,
                       chase=brain.chasing,reason=brain.reason,transition=brain.last_chase,
                       cactus=brain.cactus,edge=brain.drop,swimming=brain.swimming)
            print(json.dumps(row,default=lambda x:x.item()),file=f)
            if step%100==0 or info['newly'] or m in ('craft_torch','place_torch','seal_above'):print(uid,step,row['ticks'],phase,m,info['newly'],time.ctime(),flush=True)
            if done:break
    ep=info['episode'] if done else env.episode_summary(False)
    assert len(env.frames)==len(env.trace)==step+1
    render.save_replay(str(p),'student',dict(frames=np.stack(env.frames),trace=env.trace,episode=ep,seed=seed))
    render.render_replay(str(p/'replays/student.npz'),str(p/'replay.html'),max_frames=4000)
    write(p/'result.json',dict(**meta,episode=ep))
    print('DONE',uid,step,ep['score'],ep['collected'],flush=True)
try:play()
finally:env.close()
