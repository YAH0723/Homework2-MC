"""Native 128 teacher collection. Run from the repo with python -m scripts.collect_route3."""
import argparse
import hashlib
import fcntl
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np

from mc_rl.expert import Expert
from mc_rl.macros import ACTION_SCHEMA, MACROS, schema_for
from mc_rl.features import vector_size
from mc_rl.render import render_replay, save_replay
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.tasks import TASK_NAMES
from survive_day.constants import EVAL_SEEDS

ROOT = Path(__file__).resolve().parents[1]
NAMES = MACROS


def encode(value):
    return json.dumps(value, default=lambda v: v.tolist(), allow_nan=False, ensure_ascii=False)


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(encode(value) + '\n', encoding='utf8')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(jobs):
    if not isinstance(jobs, list) or not jobs:
        raise ValueError('Need a nonempty list of jobs')
    splits = {}
    for j in jobs:
        seed = j['seed']
        if type(seed) != int or not 0 <= seed < 2**31 or seed in EVAL_SEEDS:
            raise ValueError(f'Forbidden seed {seed}')
        if j['task'] not in TASK_NAMES or type(j['steps']) != int or j['steps'] < 1:
            raise ValueError(j)
        limit = j.get('search_limit')
        if limit is not None and (type(limit) != int or limit < 1 or
                                  j['task'] not in ('wood', 'craft', 'tools', 'survive_day')):
            raise ValueError('search_limit requires a positive initial wood-search budget')
        if j['split'] not in ('train', 'dev', 'diagnostic') or splits.setdefault(seed, j['split']) != j['split']:
            raise ValueError(f'Invalid or conflicting split for {seed}')


def register(path, jobs):
    # Shared append-only map ownership. Pre-register reserved worlds as "locked".
    validate(jobs)
    with path.open('a+', encoding='utf8') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        owners = {}
        for line in f:
            item = json.loads(line)
            if owners.setdefault(item['seed'], item['split']) != item['split']:
                raise ValueError('Conflicting existing world registry')
        for j in jobs:
            if owners.get(j['seed'], j['split']) != j['split']:
                raise ValueError(f"World {j['seed']} reserved for another split")
        for j in jobs:
            if j['seed'] not in owners:
                f.write(encode(dict(seed=j['seed'], split=j['split'])) + '\n')
                owners[j['seed']] = j['split']
        f.flush()


class NativeEnv(TaskEnv):
    def observation(self, raw):
        # Fail before accepting a silently resized, padded or missing game frame.
        image = np.asarray(raw.get('pov'))
        if image.shape != (128, 128, 3) or image.dtype != np.uint8:
            raise ValueError(f'Expected native 128 RGB uint8, got {image.shape} {image.dtype}')
        obs = super().observation(raw)
        if obs['vec'].shape != (vector_size(),) or schema_for(len(NAMES)) != ACTION_SCHEMA or not np.isfinite(obs['vec']).all():
            raise ValueError('Unexpected Route 3 feature schema')
        return obs


def archive(job, env, folder):
    folder.mkdir()
    raw = folder / 'raw'
    raw.mkdir()
    save(folder / 'job.json', job)
    start = time.monotonic()
    env.expert = Expert(seed=job['seed'])
    obs = env.reset(job['task'], job['seed'])
    reset = time.monotonic() - start
    counts = Counter()
    stop = 'collector_limit'
    saw_resource = False
    with (folder / 'trace.jsonl').open('x', encoding='utf8') as log:
        for i in range(job['steps']):
            before = dict(env.state)
            priv = env.priv or {}
            # Optional sampling cut for resource-free starts. Never changes the chosen action.
            logs = len(priv.get('logs') or [])
            ray = priv.get('ray') or {}
            saw_resource |= bool(logs or ray.get('type') == 'log' or before['log'])
            proposal = env.expert.act(env.state, priv, env.mem, env.tracker)
            idx = NAMES.index(proposal)
            mask = obs['mask'].copy()
            if before['pitch'] == 0:
                mask[NAMES.index('look_level')] = False
            legal = bool(mask[idx])
            action = idx if legal else NAMES.index('noop')
            # Preserve even rejected proposals. They are never exported as noop targets.
            np.savez_compressed(raw / f'{i:06d}.npz', pov=obs['pov'], vec=obs['vec'],
                                mask=mask, env_mask=obs['mask'], labels=idx if legal else -1,
                                groups=job['seed'])
            audit = dict(day_stage=env.expert.day_stage, day_reason=env.expert.day_reason,
                         navigation=env.expert.nav.note.copy(), search_focus=env.expert.focus,
                         sight=env.expert.sight.audit, sensor_entities=len(priv.get("entities", [])),
                         pickup_active=env.expert.pickup_active,
                         nearby_dropped_logs=sum(e["name"] in ("log", "log2")
                                                 for e in priv.get("entities", [])),
                         flood_risk=env.expert._flood_risk(priv), nearby_logs=logs, ray=priv.get('ray'),
                         target=env.expert.nav.note.get("goal") if env.expert.nav.terrain else env.expert.target,
                         water_escape=env.expert.water_escape, dry_steps=env.expert.dry_steps,
                         bank=env.expert.bank, bank_stall=env.expert.bank_stall)
            camp=getattr(env.expert,'mining_camp',None)
            if camp is not None:audit['mining_camp']=camp.info()
            obs, reward, done, info = env.step(action)
            if info['macro'] != NAMES[action]:
                raise RuntimeError('Executed macro mismatch')
            audit["torch_sealed_total"] = env.tracker.events.get("torch_sealed", 0)
            row = dict(row=i, source='rule_teacher', proposal=proposal, legal=legal,
                       executed=info['macro'], before=before, after=env.state, audit=audit,
                       reward=reward, milestones=info['newly'], done=done)
            log.write(encode(row) + '\n')
            log.flush()
            counts[info['macro']] += 1
            if done:
                stop = 'environment'
                break
            if camp is not None and camp.phase=='failed':
                stop='experimental_teacher_failure'
                break
            if (job.get('search_limit') == i+1 and not saw_resource and not env.state['log']
                    and not (env.priv or {}).get('logs') and not env.expert.water_escape):
                stop = 'search_limit_no_local_log'
                break
    np.save(folder / 'final_pov.npy', obs['pov'])
    elapsed = time.monotonic() - start
    ep = env.episode_summary(env.state['alive'] < .5)
    replay = save_replay(folder, 'teacher', dict(frames=np.stack(env.frames), seed=job['seed'],
                        trace=json.loads(encode(env.trace)), episode=json.loads(encode(ep))))
    render_replay(replay, max_frames=len(env.frames))
    result = dict(job=job, rows=i+1, actions=counts, reset_s=reset, elapsed_s=elapsed,
                  stop=stop, episode=ep,
                  trace_sha=sha(folder / 'trace.jsonl'))
    if getattr(env.expert,'mining_camp',None) is not None:
        result['mining_camp']=env.expert.mining_camp.info()
        result['course_compatible']=True
    save(folder / 'result.json', result)
    print(encode(result), flush=True)
    return i+1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int, required=True)
    p.add_argument('--registry', type=Path, default=ROOT/'runs'/'route3-worlds.jsonl')
    args = p.parse_args()
    jobs = json.loads(args.jobs.read_text(encoding='utf-8-sig'))
    validate(jobs)
    if sum(j['steps'] for j in jobs) > args.limit:
        p.error('Job maxima exceed batch limit')
    out = args.out
    out.mkdir(parents=True)
    args.registry.parent.mkdir(parents=True, exist_ok=True)
    register(args.registry, jobs)
    src = out / 'source'
    src.mkdir()
    files = list((ROOT / 'mc_rl').glob('*.py')) + [Path(__file__), Path(__file__).with_name('export_route3.py')]
    for f in files:
        shutil.copyfile(f, src / f.name)
    save(out / 'manifest.json', dict(jobs=jobs, macros=NAMES, native=128, repeat=8,
         action_schema=ACTION_SCHEMA, vector_size=vector_size(),
         source='rule_teacher', hashes={p.name: sha(p) for p in src.glob('*.py')}))
    env = NativeEnv(make_base_factory(resolution=(128,128)), record=True, pov_size=128)
    try:
        for i, job in enumerate(jobs):
            folder = out / f"{i:03d}-{job['task']}-{job['seed']}"
            try:
                archive(job, env, folder)
                from scripts.export_route3 import export
                export(folder, out / 'paired' / folder.name)
            except BaseException as exc:
                save(out / 'interrupted.json', dict(folder=folder.name, error=repr(exc)))
                raise
    finally:
        env.close()


if __name__ == '__main__':
    main()
