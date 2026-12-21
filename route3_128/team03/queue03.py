"""Team03. Natural spawn throughout; preflight coordinates never reach the teacher."""
import csv
import json
import os
import sys
import time
import tarfile
import hashlib
from collections import Counter
from pathlib import Path

import team
from gate_rules import reasons
from team import folder, read, resume, store, digest

BASE = Path(__file__).resolve().parent
from board03 import group_id
TEACHER = '2bd7a9b0ee8b8b5863cac95e69e6da758d4ac22d2aad338f29cb95ed4c21a6fc'
PARENT = '5377b2a9ce0322a6df3a3e29c0aed247ac6b782096fc3e91f225d808e38989d2'


def table(fn):
    with (BASE/fn).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def groups():
    available = ''.join(m for m in 'ABC' if (BASE/(m+'.csv')).is_file())
    assert available in ('ABC','C','B')
    return available


def check_selection(selected, rounds, draft, banned):
    """Check every original, rejection, replacement link and final choice."""
    assert len(draft) == len(selected) == 100*len(groups())
    keys = [(m,i) for m in groups() for i in range(1,101)]
    slot = lambda r:(r['machine'],int(r['order']))
    assert list(map(slot, draft)) == list(map(slot, selected)) == keys
    seen, by_slot = set(), {k:[] for k in keys}
    for r in rounds:
        seed = int(r['seed'])
        assert 0 < seed < 2**31 and seed not in banned and seed not in seen, seed
        seen.add(seed)
        by_slot[slot(r)].append(r)
    for source, final in zip(draft, selected):
        seq = by_slot[slot(final)]
        assert seq and seq[0]['seed']==source['seed'] and seq[-1]==final
        assert source['spawn']=='natural'
        for index,r in enumerate(seq):
            assert int(r['attempt'])==index and r['original']==source['seed']
            assert r['task']==source['task'] and r['split']==source['split'] in ('train','val')
            assert (int(r['seed'])%20==1)==(r['split']=='val')
            assert r['stage']==('pilot' if int(r['order'])<=4 else r['split'])
            why = reasons(r,r['task'])
            assert r['assessment']==('、'.join(why) or '通过')
            assert bool(why)==(index<len(seq)-1),r['seed']


def roster(group):
    if not __debug__ or group not in list(groups()):raise SystemExit('当前包只支持组别 '+groups())
    assert team.ID == TEACHER and team.PACKAGE == PARENT
    assert len(team.MACROS)==33
    banned = set(team.EVAL_SEEDS)
    for fn in ('reserved.csv','schedule.csv','screening.csv'):
        banned.update(int(r['seed']) for r in team.table(fn))
    rows = table('PLAN.csv')
    check_selection(rows,table('screening.csv'),table('draft.csv'),banned)
    assert rows==sum([table(m+'.csv') for m in groups()],[])
    quotas = table('QUOTAS.csv')
    assert {r['task'] for r in quotas}==set(team.TEACHERS)
    for m in groups():
        part = [r for r in rows if r['machine']==m]
        assert Counter(r['split'] for r in part)=={'train':78,'val':22}
        for split in ('train','val'):
            col = 'train_per_person' if split=='train' else 'validation_per_person'
            assert Counter(r['task'] for r in part if r['split']==split)=={q['task']:int(q[col]) for q in quotas}
        assert [j['task'] for j in part if j['stage']=='pilot']==['wood','tools','eat','torch']
    identity=group_id(group)
    return [dict(task=r['task'],seed=int(r['seed']),round=int(r['order']),machine=group,
                 stage=r['stage'],split=r['split'],batch='Team03-'+group+'-natural04',
                 snapshot=identity,teacher_snapshot=TEACHER,spawn_policy='natural',training_enabled=False)
            for r in rows if r['machine']==group]


def inventory(run,jobs,deep=False):
    records=[]
    for j in jobs:
        p=folder(run,j)
        if not resume(p,j,deep):
            continue
        s=read(p/'summary.json')
        a=read(p/'checked.json')
        assert s['teacher_class']==team.TEACHERS[j['task']].__name__
        assert s['source']=='route3_128_teacher' and s['side']==j['split']
        if deep:
            from mc_rl.imitation import load_demos
            data=load_demos([str(p/'demo.npz')])
            n=s['steps']
            assert data['vec'].shape==(n,67) and data['pov'].shape==(n,128,128,3)
            assert data['mask'].shape==(n,33) and (data['groups']==j['seed']).all()
            del data
        records.append(dict(**j,steps=s['steps'],ticks=s['ticks'],score=s['episode']['score'],
                            valid=a['valid'],marks=a['marks'],seconds=s['seconds']))
    store(run/'progress.json',records)
    print('已核验',len(records),'/100，达标',sum(i['valid'] for i in records),
          '原始决策',sum(i['steps'] for i in records),flush=True)
    return records


def pack(run,jobs):
    """Four independent packages for file services with upload size limits."""
    prefix=jobs[0]['batch']+'-'+jobs[0]['snapshot'][:12]
    for start in range(0,len(jobs),25):
        part=jobs[start:start+25]
        name=f'{prefix}-{start+1:03d}-{start+len(part):03d}.tar'
        dest=run.parent/name
        sums=run.parent/(name+'.sha256')
        if dest.exists() or sums.exists():
            with dest.open('rb') as f:
                h=hashlib.sha256()
                for block in iter(lambda:f.read(1024*1024),b''):
                    h.update(block)
            assert sums.read_text().strip()==h.hexdigest()+'  '+name,'已有交接包校验失败'
            print('已打包，保留',dest)
            continue
        tmp=dest.with_suffix('.tar.part')
        with tarfile.open(tmp,'w') as tar:
            for f in ('jobs.json','progress.json','version.json'):
                tar.add(run/f,arcname=prefix+'/'+f)
            for job in part:
                p=folder(run,job)
                assert not p.is_symlink()
                for f in sorted(p.rglob('*')):
                    assert not f.is_symlink()
                    if f.is_file() and not f.name.startswith('.'):
                        tar.add(f,arcname=prefix+'/'+str(f.relative_to(run)))
        h=hashlib.sha256()
        with tmp.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):
                h.update(block)
        tmp.rename(dest)
        sums.write_text(h.hexdigest()+'  '+name+'\n')
        print('已打包',dest)


def execute(run,jobs,mode):
    plan=run/'jobs.json'
    version=dict(batch=jobs[0]['batch'],teacher=TEACHER,manifest=jobs[0]['snapshot'],package=PARENT,
                 resolution=128,macros=33,action_repeat=8,training_enabled=False)
    if plan.exists():
        assert read(plan)==jobs,'当前目录属于另一套队列'
        if (run/'version.json').exists():
            assert read(run/'version.json')==version
        else:
            assert not (run/'demo').exists()
    elif (run/'demo').exists() or (run/'version.json').exists():
        raise SystemExit('已有原片或旧版本，请保留原目录，检查 jobs.json')
    print('第三批',jobs[0]['machine'],'100张自然出生，教师',TEACHER[:12],'清单',jobs[0]['snapshot'][:12])
    if mode=='check':
        for j in jobs:print(j['round'],j['split'],j['task'],j['seed'])
        return
    if mode in ('verify','pack'):
        assert plan.exists() and read(run/'version.json')==version
        done=inventory(run,jobs,True)
        if len(done)!=len(jobs):
            raise SystemExit('核验未满100局，请续采，不要补选成功局')
        if mode=='pack':pack(run,jobs)
        return
    assert mode in ('pilot','all')
    run.mkdir(parents=True,exist_ok=True)
    if not plan.exists():store(plan,jobs)
    store(run/'version.json',version)
    os.chdir(run)
    inventory(run,jobs)
    env=None
    try:
        for j in (jobs[:4] if mode=='pilot' else jobs):
            if (run/'STOP_AFTER_MAP').exists():break
            p=folder(run,j)
            if resume(p,j):continue
            if not (p/'summary.json').is_file():
                if p.exists():
                    save=run/'interrupted'/str(time.time_ns())
                    save.mkdir(parents=True)
                    p.rename(save/p.name)
                    print('技术中断，旧前缀存入',save)
                if env is None:
                    env=team.Pilot(team.make_base_factory('minerl',privileged=True,action_repeat=8,resolution=(128,128)),
                                   expert=team.Expert(seed=1000),record=True,record_every=1,action_repeat=8,pov_size=128)
                print('地图',j['round'],j['split'],j['task'],j['seed'],flush=True)
                team.capture(env,j,p)
            s=read(p/'summary.json')
            assert all(s[k]==v for k,v in j.items())
            if not (p/'REVIEW.html').exists():team.build(p)
            result=team.checked(p,write=True)
            team.annotate(p)
            store(p/'ready.json',dict(job=j,verified=True,valid=result['valid'],end=time.time()))
            inventory(run,jobs)
    finally:
        if env is not None:env.close()
    store(run/'status.json',dict(state='本轮命令结束',mode=mode))


if __name__=='__main__':
    if not __debug__:raise SystemExit('必须开启校验，不支持 Python -O')
    mode,group=sys.argv[1:]
    execute(BASE/'results'/group,roster(group),mode)
