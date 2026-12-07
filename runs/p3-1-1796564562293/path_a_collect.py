import json
from pathlib import Path
import sys
from time import monotonic

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"p3-0-1796561944836"))
import p30_real as real
from mc_rl.task_env import TaskEnv,make_base_factory

STAGES=[("wood",1801,75),("wood",1867,80),("craft",1868,80),("eat",1869,200)]
started=monotonic()
out=ROOT/"bc-a-collection"
out.mkdir()
env=TaskEnv(make_base_factory("minerl",resolution=(64,64)),record=True,record_every=2,
            expert=real.WatchedExpert(seed=27),action_repeat=8,pov_size=64)
rows=[]
try:
    for task,seed,cap in STAGES:
        if monotonic()-started>335:
            break
        rows.append(real.trace_attempt(env,out/f"{task}-{seed}",task,seed,cap,
                                       save_data=True,deadline=started+395,assist_hunger=False))
finally:
    env.close()
    (out/"summary.json").write_text(json.dumps(dict(runtime_s=round(monotonic()-started,2),attempts=rows),indent=2)+"\n")

