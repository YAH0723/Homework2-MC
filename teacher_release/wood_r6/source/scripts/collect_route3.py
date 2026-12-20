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
from mc_rl.macros import LEGACY_COUNT, MACROS, NUM_MACROS
from mc_rl.render import render_replay, save_replay
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.tasks import TASK_NAMES
from mc_rl.privileged import GRID_MIN, GRID_MAX, GRID_SHAPE
from survive_day.constants import EVAL_SEEDS

ROOT = Path(__file__).resolve().parents[1]
NAMES = MACROS[:LEGACY_COUNT]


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
        if 'goal_logs' in j and (type(j['goal_logs']) != int or j['goal_logs'] < 1 or j['task'] != 'wood'):
            raise ValueError('goal_logs requires a positive wood collection goal')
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
    def __init__(self, *args, action_count=LEGACY_COUNT, **kwargs):
        if action_count not in (LEGACY_COUNT, NUM_MACROS):
            raise ValueError('Unsupported Route 3 action count')
        self.route3_names = MACROS[:action_count]
        super().__init__(*args, **kwargs)

    def reset(self,*args,**kwargs):
        from mc_rl.grid_tracking import GridTracker
        self.grid_tracker=GridTracker()
        return super().reset(*args,**kwargs)

    def observation(self, raw):
        # Fail before accepting a silently resized, padded or missing game frame.
        image = np.asarray(raw.get('pov'))
        if image.shape != (128, 128, 3) or image.dtype != np.uint8:
            raise ValueError(f'Expected native 128 RGB uint8, got {image.shape} {image.dtype}')
        if len(self.route3_names)==NUM_MACROS:
            self.priv=self.grid_tracker.update(self.state,self.priv)
        obs = super().observation(raw)
        if obs['vec'].shape != (67,) or not np.isfinite(obs['vec']).all():
            raise ValueError('Unexpected Route 3 feature schema')
        return obs


def archive(job, env, folder, full_audit=False, teacher_options=None):
    folder.mkdir()
    raw = folder / 'raw'
    raw.mkdir()
    private = folder / 'teacher-input'
    if full_audit:
        private.mkdir()
    save(folder / 'job.json', job)
    from mc_rl.privileged import reset_sensor_diagnostics,sensor_diagnostics
    reset_sensor_diagnostics()
    start = time.monotonic()
    names = env.route3_names
    env.expert = Expert(seed=job['seed'], **(teacher_options or {}))
    obs = env.reset(job['task'], job['seed'])
    reset = time.monotonic() - start
    counts = Counter()
    last_recovery_report=-1000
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
            if full_audit:
                context = {key:getattr(env.expert,key,None) for key in (
                    'target','best_dist','no_progress','chops','pickup_until','pickup_cooldown',
                    'water_escape','bank','bank_stall','dry_steps','day_stage','day_reason')}
                context['blacklist'] = [list(p) for p in env.expert.blacklist]
                context['attempts'] = [dict(point=list(p),count=n) for p,n in env.expert.attempts.items()]
                context['memory'] = dict(vars(env.mem))
                context['visible_tree'] = env.expert.visible_tree.summary() if env.expert.visible_tree else None
                # Separate teacher-only sidecar; export_route3 reads raw/ only.
                np.savez_compressed(private / f'{i:06d}.npz',
                    grid=np.asarray(priv.get('grid',[]),dtype=np.int8),
                    grid_offset=np.asarray(priv.get('grid_offset',(0.,0.,0.)),dtype=np.float32),
                    logs=np.asarray(priv.get('logs',[]),dtype=np.float32).reshape(-1,3),
                    entities_json=encode(priv.get('entities',[])),ray_json=encode(priv.get('ray')),
                    grid_anchor_json=encode(priv.get('grid_anchor')),
                    sensor_diagnostics_json=encode(sensor_diagnostics()),
                    state_json=encode(before),expert_before_json=encode(context))
            proposal = env.expert.act(env.state, priv, env.mem, env.tracker)
            idx = names.index(proposal)
            mask = obs['mask'][:len(names)].copy()
            if before['pitch'] == 0:
                mask[names.index('look_level')] = False
            legal = bool(mask[idx])
            action = idx if legal else names.index('noop')
            # Preserve even rejected proposals. They are never exported as noop targets.
            np.savez_compressed(raw / f'{i:06d}.npz', pov=obs['pov'], vec=obs['vec'],
                                mask=mask, env_mask=obs['mask'][:len(names)], labels=idx if legal else -1,
                                groups=job['seed'])
            audit = dict(day_stage=env.expert.day_stage, day_reason=env.expert.day_reason,
                         pickup_active=env.expert.pickup_active,
                         nearby_dropped_logs=sum(e["name"] in ("log", "log2")
                                                 for e in priv.get("entities", [])),
                         flood_risk=env.expert._flood_risk(priv), nearby_logs=logs, ray=priv.get('ray'), target=env.expert.target,
                         water_escape=env.expert.water_escape, dry_steps=env.expert.dry_steps,
                         bank=env.expert.bank, bank_stall=env.expert.bank_stall)
            audit['visible_tree'] = env.expert.visible_tree.summary() if env.expert.visible_tree else None
            audit['grid_anchor'] = priv.get('grid_anchor')
            obs, reward, done, info = env.step(action)
            if info['macro'] != names[action]:
                raise RuntimeError('Executed macro mismatch')
            row = dict(row=i, source='rule_teacher', proposal=proposal, legal=legal,
                       executed=info['macro'], before=before, after=env.state, audit=audit,
                       reward=reward, milestones=info['newly'], done=done)
            log.write(encode(row) + '\n')
            log.flush()
            counts[info['macro']] += 1
            visual=env.expert.visible_tree
            if visual is not None and visual.skill_status=='blocked' and before['ticks']-last_recovery_report>=100:
                last_recovery_report=before['ticks']
                print(encode(dict(event='teacher_recovery',seed=job['seed'],decisions=i+1,
                    game_ticks=env.state['ticks'],reason=visual.audit.get('reason'),
                    attempts=visual.recovery_attempts,logs=env.state['log'])),flush=True)
            if env.state['log']>before['log']:
                print(encode(dict(event='inventory_gain',seed=job['seed'],decisions=i+1,
                    game_ticks=env.state['ticks'],before=before['log'],logs=env.state['log'],
                    delta=env.state['log']-before['log'])),flush=True)
            if (i+1) % 10 == 0:
                print(encode(dict(event='teacher_progress',seed=job['seed'],decisions=i+1,
                    game_ticks=env.state['ticks'],logs=env.state['log'],life=env.state['life'],
                    macro=info['macro'],nearby_logs=logs)),flush=True)
            if done:
                stop = 'environment'
                break
            if job.get('goal_logs') and env.state['log'] >= job['goal_logs']:
                stop = 'collection_goal_logs'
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
    save(folder / 'result.json', result)
    print(encode(result), flush=True)
    return i+1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int, required=True)
    p.add_argument('--registry', type=Path, default=ROOT/'runs'/'route3-worlds.jsonl')
    p.add_argument('--full-teacher-audit', action='store_true', help='Save teacher-only sensor/state sidecars; never exported as student inputs')
    p.add_argument('--teacher-mode', choices=('map_greedy','visual_first'), default='map_greedy')
    p.add_argument('--visibility-radius', type=float, default=14.)
    p.add_argument('--scan-direction', type=int, choices=(-1,1), default=1)
    args = p.parse_args()
    jobs = json.loads(args.jobs.read_text(encoding='utf-8-sig'))
    validate(jobs)
    if args.teacher_mode == 'visual_first' and any(j['task'] != 'wood' for j in jobs):
        p.error('The visual-first teacher currently supports wood jobs only')
    if not 0 < args.visibility_radius <= 14:
        p.error('Visibility radius must be positive and at most the 14-block sensor bound')
    names = MACROS if args.teacher_mode == 'visual_first' else NAMES
    repeat = 2 if args.teacher_mode == 'visual_first' else 8
    teacher_options = dict(visual_first=args.teacher_mode == 'visual_first',
                           visibility_radius=args.visibility_radius, scan_direction=args.scan_direction)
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
    save(out / 'manifest.json', dict(jobs=jobs, macros=names, native=128, repeat=repeat,
         source='rule_teacher', full_teacher_audit=args.full_teacher_audit,
         teacher_mode=args.teacher_mode, visibility_radius=args.visibility_radius, scan_direction=args.scan_direction,
         action_contract='visual47-scan3-v2' if args.teacher_mode == 'visual_first' else 'legacy33',
         teacher_grid=dict(min=GRID_MIN,max=GRID_MAX,shape=GRID_SHAPE),
         hashes={p.name: sha(p) for p in src.glob('*.py')}))
    env = NativeEnv(make_base_factory(resolution=(128,128),action_repeat=repeat), action_repeat=repeat,
                    record=True, pov_size=128, action_count=len(names))
    try:
        for i, job in enumerate(jobs):
            folder = out / f"{i:03d}-{job['task']}-{job['seed']}"
            try:
                archive(job, env, folder, full_audit=args.full_teacher_audit, teacher_options=teacher_options)
                from scripts.export_route3 import export
                export(folder, out / 'paired' / folder.name)
            except BaseException as exc:
                save(out / 'interrupted.json', dict(folder=folder.name, error=repr(exc)))
                raise
    finally:
        env.close()


if __name__ == '__main__':
    main()
