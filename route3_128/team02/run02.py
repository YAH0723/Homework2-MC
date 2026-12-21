"""Single machine Team02. The parent directory is the unchanged Team01 release."""
import csv, json, sys, time, os, tarfile, hashlib
from collections import Counter
from pathlib import Path
from gate_rules import reasons
from team import (roster as original, folder, resume, read, checked, annotate, capture, build,
                  store, make_base_factory, Expert, MACROS, TEACHERS, jobs_for, digest, ID)
from upgrade03 import effective
from shifted import BatchPilot, verify_spawn, same
HERE=Path(__file__).resolve().parent
VERSION=digest(HERE/'plan.sha256')
def table(name):
    with (HERE/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def roster(machine):
    rows=table('PLAN.csv')
    assert rows==sum([table(k+'.csv') for k in 'ABC'],[])
    old={j['seed']:j for m in 'ABC' for j in original(m)}
    assert len(rows)==90 and len(old)==90 and set(old)=={int(j['seed']) for j in rows}
    assert Counter(j['task'] for j in rows if j['split']=='val')==Counter({t:2 for t in TEACHERS})
    for j in rows:
        seed=int(j['seed'])
        a=old[seed]
        assert j['task'] in TEACHERS and a['task']==j['first_task']!=j['task']
        assert (j['machine'],j['split'],int(j['first_order']))==(a['machine'],a['split'],a['round'])
        assert (seed%20==1)==(j['split']=='val')==(j['stage']=='val')
        assert not reasons(j,j['task'])
        jobs_for(j['task'],[seed])
    part=[j for j in rows if j['machine']==machine]
    assert [int(j['order']) for j in part]==list(range(1,31))
    assert [j['task'] for j in part if j['stage']=='pilot']==['wood','tools','eat','torch']
    assert len(MACROS)==33 and all(j['stage']=='pilot' for j in part[:4])
    return [dict(task=j['task'],seed=int(j['seed']),round=int(j['order']),split=j['split'],
                 stage=j['stage'],machine=machine,batch='Team02-'+machine+'-shift01',snapshot=VERSION,
                 first_task=j['first_task'],teacher_snapshot=ID,spawn_policy='shift64' if j['split']=='train' else 'natural',
                 training_enabled=False) for j in part]

def check_position(p,j):
    a=read(p/'spawn.json')
    verify_spawn(a,j)
    with (p/'decisions.jsonl').open() as f:first=json.loads(f.readline())
    assert same(a['actual'],[first[k+'_before'] for k in 'xyz']),p
    return a

def inventory(run,jobs,deep=False):
    done=[]
    for j in jobs:
        p=folder(run,j)
        if not resume(p,j,deep):continue
        a=check_position(p,j)
        result=read(p/'checked.json');s=read(p/'summary.json')
        done.append(dict(**j,steps=s['steps'],ticks=s['ticks'],seconds=s['seconds'],score=s['episode']['score'],
                         valid=result['valid'],marks=result['marks'],actual=a['actual'],spawn=a['mode'],
                         distance=a.get('distance'),scans=a['scans']))
    store(run/'progress.json',done)
    print('已核验',len(done),'/30，达标',sum(j['valid'] for j in done),'开局',dict(Counter(j['spawn'] for j in done)))
    return len(done)

def pack(run,jobs):
    # Never include unrelated folders, the environment or old trials.
    suffix=jobs[0]['batch']+'-'+VERSION[:10]
    dest=run.parent/(suffix+'.tar')
    if dest.exists():raise SystemExit('已存在 '+str(dest)+'，请先保留并改名旧包。')
    tmp=dest.with_suffix('.tar.part')
    with tarfile.open(tmp,'w') as tar:
        for file in ['jobs.json','progress.json','version.json','import03.json','PROGRESS.html','run.log']:
            if (run/file).is_file():tar.add(run/file,arcname=suffix+'/'+file)
        for j in jobs:
            p=folder(run,j)
            for file in p.rglob('*'):
                assert not file.is_symlink()
                if file.is_file():tar.add(file,arcname=suffix+'/'+str(file.relative_to(run)))
    tmp.rename(dest)
    h=hashlib.sha256()
    with dest.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    dest.with_suffix('.tar.sha256').write_text(h.hexdigest()+'  '+dest.name+'\n')
    print('交回文件',dest,'及同名 .sha256。保留本机原数据。')

def release(jobs, imported=0):
    return dict(batch=jobs[0]['batch'],teacher=ID,manifest=VERSION,training_enabled=False,imported03=imported)

def main(mode,m):
    if not __debug__ or m not in 'ABC' or len(m)!=1:raise SystemExit('invalid group or -O')
    jobs=roster(m)
    run=HERE/'results'/m
    current=jobs
    jobs=effective(run,current)
    print('Team02',m,VERSION[:12],'04 教师',ID[:12],len(jobs),'局',Counter(j['split'] for j in jobs))
    if mode=='check':
        import scipy.ndimage
        for j in jobs:print(j['round'],j['task'],j['seed'],j['spawn_policy'])
        return
    plan=run/'jobs.json'
    if plan.exists():assert read(plan)==jobs,'任务或版本变更，需独立目录'
    elif (run/'demo').exists():raise SystemExit('存在未登记数据，请保留并用独立新目录')
    if mode in ('verify','pack'):
        if not plan.exists() or inventory(run,jobs,True)!=30:raise SystemExit('未满30局，暂不交包')
        if mode=='pack':pack(run,jobs)
        return
    assert mode in ('pilot','rest')
    if mode=='rest' and not all(resume(folder(run,j),j) for j in jobs[:4]):
        raise SystemExit('先完成本组首四局')
    run.mkdir(parents=True,exist_ok=True)
    if not plan.exists():store(plan,jobs)
    store(run/'version.json',release(current, sum(j['snapshot']!=VERSION for j in jobs)))
    os.chdir(run)
    inventory(run,jobs)
    env=None
    try:
        for j in (jobs[:4] if mode=='pilot' else jobs[4:]):
            if (run/'STOP_AFTER_MAP').exists():break
            p=folder(run,j)
            if resume(p,j):continue
            assert j['snapshot']==VERSION, '不能用当前代码重录旧版本'
            if not (p/'summary.json').exists():
                if p.exists():
                    save=run/'interrupted'/str(time.time_ns())
                    save.mkdir(parents=True);p.rename(save/p.name)
                if env is None:
                    env=BatchPilot(make_base_factory('minerl',privileged=True,action_repeat=8,resolution=(128,128)),
                                   expert=Expert(seed=1000),record=True,record_every=1,action_repeat=8,pov_size=128)
                print('地图',j['round'],j['task'],j['seed'],j['spawn_policy'])
                env.prepare(j,p)
                capture(env,j,p)
            meta=read(p/'summary.json')
            assert all(meta[k]==v for k,v in j.items())
            check_position(p,j)
            if not (p/'REVIEW.html').exists():build(p)
            v=checked(p,write=True)
            annotate(p)
            store(p/'ready.json',dict(job=j,verified=True,valid=v['valid'],end=time.time()))
            inventory(run,jobs)
    finally:
        if env is not None:env.close()
    store(run/'status.json',dict(state='命令结束',mode=mode))

if __name__=='__main__':main(*sys.argv[1:])
