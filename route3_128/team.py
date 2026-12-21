"""Team01, one frozen teacher and three disjoint queues. No student training."""
import argparse, csv, fcntl, hashlib, json, os, sys, time
from pathlib import Path
from collections import Counter
from collect import (Pilot, Expert, make_base_factory, TEACHERS, MACROS, EVAL_SEEDS,
                     jobs_for, capture, build, checked, store)

from gate_rules import require_clearance
LEGACY='64e15d714b6df0573440ff615c548b392207750bd91c72e1d66fc2d071acddcd'
HERE=Path(__file__).resolve().parent
ID=hashlib.sha256((HERE/'frozen.sha256').read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text(encoding='utf-8'))
def table(name):
    with (HERE/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def roster(machine):
    rows=table('schedule.csv')
    require_clearance(rows,table('resources.csv'))
    reserve=table('reserved.csv')
    assert len(rows)==90 and len(reserve)==10
    nums=[int(r['seed']) for r in rows+reserve]
    assert len(set(nums))==100 and not set(EVAL_SEEDS).intersection(nums)
    assert len(MACROS)==33 and set(TEACHERS)==set(r['task'] for r in rows)
    assert Counter(r['task'] for r in rows if r['split']=='val')==Counter({t:2 for t in TEACHERS})
    assert rows==sum([table(k+'.csv') for k in 'ABC'],[])
    for r in rows:
        assert r['split'] in ('train','val') and r['stage'] in ('pilot','train','val')
        assert (int(r['seed'])%20==1)==(r['split']=='val')==(r['stage']=='val')
        jobs_for(r['task'],[int(r['seed'])])
    part=[r for r in rows if r['machine']==machine]
    assert [int(r['order']) for r in part]==list(range(1,31))
    assert [r['task'] for r in part if r['stage']=='pilot']==['wood','tools','eat','torch']
    return [dict(task=r['task'],seed=int(r['seed']),round=int(r['order']),split=r['split'],
                 stage=r['stage'],machine=machine,batch='Team01',snapshot=ID) for r in part]

def folder(run,j):return run/'demo'/(j['task']+'-'+str(j['seed']))
def resume(p,j,deep=False):
    if not (p/'ready.json').is_file():return False
    meta=read(p/'summary.json')
    stored=read(p/'ready.json')['job']
    assert stored in (j,dict(j,snapshot=LEGACY)) and all(meta[k]==v for k,v in stored.items()),p
    assert all((p/n).is_file() for n in ('demo.npz','actions.jsonl','decisions.jsonl','REVIEW.html','replays/teacher.npz')),p
    audit=read(p/'checked.json')
    assert audit['verified'] and audit['seed']==j['seed'] and audit['task']==j['task']
    if deep:assert json.loads(json.dumps(checked(p)))==audit,p
    return True

def inventory(run,jobs,deep=False):
    done=[]
    for j in jobs:
        p=folder(run,j)
        if not resume(p,j,deep):continue
        a=read(p/'checked.json')
        s=read(p/'summary.json')
        recorded=dict(j,snapshot=s['snapshot'])
        done.append(dict(**recorded,steps=s['steps'],ticks=s['ticks'],score=s['episode']['score'],
                         valid=a['valid'],marks=a['marks'],seconds=s['seconds']))
    print(run.name,len(done),'/ 30 已核验，任务达标',sum(x['valid'] for x in done),
          '原始步数',sum(x['steps'] for x in done),'实际进食局数',sum('进食' in dict(x['marks']) for x in done),
          '合成火把局数',sum('制火把' in dict(x['marks']) for x in done),flush=True)
    if deep or run.exists():store(run/'progress.json',done)
    return done

def run_team(mode,name,jobs,run):
    if mode=='check':
        print('出生资源筛查与清单核验通过',name,'128×128 / 33 / repeat=8','教师和清单',ID)
        for j in jobs:print(j['round'],j['stage'],j['task'],j['seed'])
        return
    if mode=='verify':
        if not run.is_dir():raise SystemExit('没有待核验的目录')
        inventory(run,jobs,True)
        return
    plan=run/'jobs.json'
    if mode=='rest' and not all(resume(folder(run,j),j) for j in jobs[:4]):
        raise SystemExit('请先完成本机首四局')
    run.mkdir(parents=True,exist_ok=True)
    os.chdir(run)
    if plan.exists():assert read(plan)==jobs,'本目录对应另一版清单'
    else:store(plan,jobs)
    env=None
    try:
        for j in (jobs[:4] if mode=='pilot' else jobs[4:]):
            p=folder(run,j)
            if resume(p,j):continue
            if (run/'STOP_AFTER_MAP').exists():
                print('已在地图间暂停');break
            if not (p/'summary.json').is_file():
                if p.exists():
                    save=run/'interrupted'/str(time.time_ns())
                    save.mkdir(parents=True)
                    p.rename(save/p.name)
                    print('保留中断原片',save)
                if env is None:
                    env=Pilot(make_base_factory('minerl',privileged=True,action_repeat=8,resolution=(128,128)),
                              expert=Expert(seed=1000),record=True,record_every=1,action_repeat=8,pov_size=128)
                print('地图',j['round'],j['stage'],j['task'],j['seed'],flush=True)
                capture(env,j,p)
            s=read(p/'summary.json')
            assert all(s[k]==v for k,v in j.items()),p
            if not (p/'REVIEW.html').exists():build(p)
            v=checked(p,write=True)
            store(p/'ready.json',dict(job=j,verified=True,valid=v['valid'],end=time.time()))
            inventory(run,jobs)
    finally:
        if env is not None:env.close()
    inventory(run,jobs)
    store(run/'status.json',dict(state='本次命令已结束',mode=mode))
    print('当前命令结束。不会自动启动下一批。')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['check','pilot','rest','verify'])
    ap.add_argument('machine',choices=list('ABC'))
    args=ap.parse_args()
    if not __debug__:raise SystemExit('不能用 Python -O')
    jobs=roster(args.machine)
    run=HERE/'results'/args.machine
    if args.mode=='check':return run_team('check',args.machine,jobs,run)
    with (HERE/'.team.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_team(args.mode,args.machine,jobs,run)
if __name__=='__main__':main()
