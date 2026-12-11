import json, csv, statistics
from pathlib import Path
d=Path(__file__).parent
def read(name):
    return json.loads((d/name).read_text())
for size in (64,128):
    runs=[read(f'play-{size}-{seed}.json') for seed in (6321,6322)]
    print(size,[(r['spawn'],r['hist'],r['episode']['milestones']) for r in runs])
    print({k:sum(r[k] for r in runs) for k in ('n','ticks','seconds','reset')})
    transfer=[read(f'transfer-{size}-{s}.json') for s in (7,17,27)]
    print('transfer',[(step, {key:round(statistics.mean(r[step][key] for r in transfer),5) for key in ('acc','recall','loss')}) for step in ('0','25','50','100')])
    scratch=[read(f'bc-{size}-{s}.json') for s in (7,17,27)]
    print('scratch',[(step, {key:round(statistics.mean(r['history'][step]['val'][key] for r in scratch),5) for key in ('accuracy','recall','loss')}) for step in range(3)])
mem=list(csv.DictReader((d/'memory.csv').open()))
print('min windows free, max WSL RSS',min(int(r['available_mib']) for r in mem),max(int(r['wsl_rss_mib']) for r in mem))
