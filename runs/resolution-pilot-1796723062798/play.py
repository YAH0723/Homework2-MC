import json, sys, time, resource
from pathlib import Path
from collections import Counter
import torch
from mc_rl.models import load_checkpoint,to_tensors
from mc_rl.task_env import TaskEnv,make_base_factory,as_batch
from mc_rl.macros import MACROS

d = Path(__file__).parent
size = int(sys.argv[1])
model,_ = load_checkpoint(str(d/f'bc-{size}-7.pt'))
model.eval()
assert model.pov_size == size
env = TaskEnv(make_base_factory(privileged=False,resolution=(size,size)),pov_size=size)
try:
    for seed in (6321,6322):
        path = d/f'play-{size}-{seed}.json'
        if path.exists():
            continue
        start = time.monotonic()
        obs = env.reset('craft',seed)
        reset = time.monotonic()-start
        spawn = [env.state[k] for k in ('x','y','z','yaw')]
        trace = []
        for i in range(32):
            with torch.no_grad():
                action = int(model.act(to_tensors(as_batch([obs]),'cpu'),deterministic=True)[0])
            obs,_,done,info = env.step(action)
            trace.append(dict(action=MACROS[action],new=info['newly'],state={k:env.state[k] for k in
                         ('x','y','z','yaw','pitch','log','planks','stick','crafting_table','life','ticks')}))
            if done:
                break
        elapsed = time.monotonic()-start-reset
        result = dict(size=size,seed=seed,spawn=spawn,reset=reset,seconds=elapsed,n=len(trace),
                      ticks=env.mem.ticks,hist=Counter(t['action'] for t in trace),
                      episode=env.episode_summary(not env.state['alive']),trace=trace,
                      rss_kib=resource.getrusage(0).ru_maxrss)
        path.write_text(json.dumps(result))
        print({k:v for k,v in result.items() if k!='trace'})
finally:
    env.close()
