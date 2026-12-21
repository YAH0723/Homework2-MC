import os,json,time,random,csv,hashlib
from pathlib import Path
import scan
from terrain import table,stats,write,atom,make_csv
from gate_rules import reasons
jobs=table('draft.csv')
assert len(jobs)==300 and len({j['seed'] for j in jobs})==300
banned=set(scan.EVAL_SEEDS)|{int(i['seed']) for name in ('reserved.csv','previous.csv') for i in table(name)}
assert not banned.intersection(int(j['seed']) for j in jobs)
used=banned|{int(j['seed']) for j in jobs}
scan.protected=banned
scan.env=None
scan.require_java8()
Path('raw').mkdir(exist_ok=True);Path('metrics').mkdir(exist_ok=True)
started=Path('started')
if not started.exists():started.write_text(str(time.time()))
def work():
    pending=sorted(jobs,key=lambda j:(int(j['order']),j['machine']))
    result=[];attempts=[]
    for j in pending:
        g=j['machine']; n=int(j['order']); attempt=int(j.get('attempt','0'));seed=int(j['seed'])
        assert ((seed%20==1)==(j['split']=='val')) and seed not in banned
        if Path('STOP').exists():return
        p=Path(f'raw/{seed}.npz')
        m=Path(f'metrics/{seed}.json')
        if not p.exists():scan.capture(seed)
        if not m.exists():write(m,stats(p))
        a=json.loads(m.read_text())
        assert a['seed']==seed
        why=reasons(a,j['task'])
        row=dict(machine=g,order=n,stage='pilot' if n<=4 else j['split'],split=j['split'],task=j['task'],**a,original=int(j.get('original',seed)),attempt=attempt,assessment='、'.join(why) or '通过')
        attempts.append(row)
        if why:
            assert attempt<50
            rng=random.Random(f"route3_team03_v1_{g}_{n}_{attempt+1}")
            base=(7+'ABC'.index(g))*100000000
            while True:
                s=rng.randrange(base,base+100000000)
                if s not in used and (s%20==1)==(j['split']=='val'):break
            used.add(s)
            pending.append(dict(j,seed=str(s),original=str(row['original']),attempt=attempt+1))
        else:result.append(row)
        if len(attempts)>=300 or len(attempts)%5==0 or not Path('report.json').exists() or len(attempts)==len(list(Path('metrics').glob('*.json'))):
            atom('screening.csv',make_csv(attempts))
            write('report.json',dict(scanned=len(attempts),approved=len(result),remaining=len(pending)-len(attempts),queue=len(pending),seconds=round(sum(r['seconds'] for r in attempts),2),noops=sum(r['noops'] for r in attempts),last=row,complete=False))
    assert len(result)==len(set(r['seed'] for r in result))==300
    atom('resources.csv',make_csv(sorted(result,key=lambda r:(r['machine'],r['order']))))
    rep=json.loads(Path('report.json').read_text());rep['complete']=True;write('report.json',rep)
try:work()
finally:
    if scan.env is not None:scan.env.close()
