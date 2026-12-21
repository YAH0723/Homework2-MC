"""Mark suspect episodes without altering demonstrations or scoring."""
import json
from collections import deque
from pathlib import Path
from runner.liveutil import atomic


def inspect(path):
    best={k:[0,0] for k in ('hold','still','local')}
    active=hold=still=0
    window=deque()
    counts={'stride':0,'cut':0,'replan':0}
    with path.open() as f:
        for text in f:
            a=json.loads(text)
            if a['sealed_after'] or a['sealed_before']:
                window.clear()
                hold=still=0
                continue
            active+=1
            idle=a['dxz']<.01 and abs(a['y']-a['y_before'])<.01
            hold=hold+1 if idle and a['action']=='sneak' else 0
            still=still+1 if idle else 0
            counts['stride']+=int(a['phase']=='主动下树' and a['action'] in ('forward','forward_jump'))
            counts['cut']+=int(a['phase']=='逐层下树' and a['action'] in ('attack','chop'))
            counts['replan']+=int(a['phase']=='重选出口')
            window.append((a['x'],a['z']))
            while any(max(q)-min(q)>3 for q in zip(*window)):
                window.popleft()
            for k,n in [('hold',hold),('still',still),('local',len(window))]:
                if n>best[k][0]:
                    best[k]=[n,a['step']+1-n]
    flags=[k for k,limit in [('hold',8),('still',48),('local',96)] if best[k][0]>=limit]
    return dict(best=best,counts=counts,flags=flags,unsealed=active)


def annotate(folder):
    out=folder/'motion.json'
    stats=inspect(folder/'decisions.jsonl')
    atomic(out,json.dumps(stats,ensure_ascii=False,indent=1))
