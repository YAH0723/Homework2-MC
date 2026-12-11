from pathlib import Path
import time, json, sys, resource
import numpy as np
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.macros import MACROS
from survive_day.constants import EVAL_SEEDS

d = Path(__file__).parent
env = TaskEnv(make_base_factory(privileged=True, resolution=(128,128)), expert=Expert(7), pov_size=128)
try:
    for seed in range(6301,6310):
        assert seed not in EVAL_SEEDS
        path = d / f'{seed}.npz'
        if path.exists():
            continue
        start = time.monotonic()
        obs = env.reset('craft',seed)
        reset = time.monotonic()-start
        rows = []
        for i in range(40):
            label = env.expert_action()
            assert obs['pov'].shape == (128,128,3) and obs['mask'][label]
            rows.append(dict(**{k:v.copy() for k,v in obs.items()}, labels=label, groups=seed))
            obs, _, done, info = env.step(label)
            if done:
                break
        elapsed = time.monotonic()-start-reset
        np.savez_compressed(path, **{k:np.stack([r[k] for r in rows]) for k in rows[0]})
        result = dict(seed=seed, split='train' if seed<=6306 else 'validation',reset=reset,seconds=elapsed,
                      n=len(rows),ticks=env.mem.ticks,actions=[MACROS[r['labels']] for r in rows],
                      episode=env.episode_summary(not env.state['alive']),rss_kib=resource.getrusage(0).ru_maxrss)
        (d/f'{seed}.json').write_text(json.dumps(result))
        print(seed,len(rows),round(elapsed,1),result['episode'].get('milestones'))
finally:
    env.close()
