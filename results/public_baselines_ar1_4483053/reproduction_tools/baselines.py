#!/usr/bin/env python3
"""Run the original course eval CLI, resume completed episodes, and summarize."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import zipfile

from doctor import PIN, inspect

HERE = Path(__file__).resolve().parent
KINDS = ('noop', 'daytime', 'random_macro')
SEEDS = (11, 23, 47, 83, 149, 211, 307, 401, 503, 607)

def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)

def revision(repo):
    return subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()

def check_environment(repo, dest):
    # Free all imported MineRL/Torch state when the check exits, before launching eval.
    with (dest / 'doctor.log').open('w', encoding='utf-8') as log:
        result = subprocess.run([sys.executable, str(HERE / 'doctor.py'), '--repo', str(repo),
                                 '--out', str(dest / 'environment.json')],
                                stdout=log, stderr=subprocess.STDOUT, timeout=120)
    if result.returncode != 0:
        raise RuntimeError('环境检查未通过；查看 ' + str(dest / 'doctor.log'))
    return read(dest / 'environment.json')

def source_check(repo):
    expected = read(HERE / 'source_reference.json')
    differences = []
    if revision(repo) != expected['commit']:
        differences.append('HEAD differs from ' + expected['commit'])
    for name, sha in expected['files'].items():
        p = repo / name
        if not p.is_file() or digest(p) != sha:
            differences.append(name)
    if differences:
        raise RuntimeError('源码与已审阅版本不一致，停止复用结果：' + ', '.join(differences))
    return expected

def protocol(repo, real=True):
    source = source_check(repo)
    versions = {}
    for name in ['numpy', 'torch', 'gym', 'minerl']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'schema_version': 1, 'environment': 'minerl' if real else 'mock',
            'task': 'survive_day', 'action_repeat': 1, 'pov_size': 64,
            'agents': list(KINDS), 'seeds': list(SEEDS), 'source': source,
            'runtime': {'python': sys.version.split()[0], 'packages': versions},
            'safety_overlay': False, 'wall_clock_cutoff': None,
            'runner_protocol_version': 1}

def signature(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()

def validate_single(path, kind, seed, environment='minerl'):
    obj = read(path)
    for key, expected in [('agent', kind), ('env_kind', environment), ('action_repeat', 1),
                          ('pov_size', 64), ('evaluation_protocol', 'official_seeds')]:
        if obj.get(key) != expected:
            raise ValueError('{}: {} must be {!r}'.format(path, key, expected))
    if obj.get('water_guard') is not False or obj.get('seeds') != [seed]:
        raise ValueError('Wrong seed or added safety overlay')
    rows = obj.get('episodes', [])
    if len(rows) != 1 or rows[0].get('seed') != seed:
        raise ValueError('Expected exactly one complete episode')
    row = rows[0]
    n = row.get('survival_steps')
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 24000:
        raise ValueError('Invalid survival_steps')
    for name in ['life', 'food', 'wall_seconds']:
        value = row.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Invalid ' + name)
    if row.get('safety_actions', 0) != 0:
        raise ValueError('Unexpected safety action')
    expected_day = n >= 23800 and row['life'] > 0 and row.get('alive', True) is not False
    if row.get('completed_day') != expected_day:
        raise ValueError('Completion rule mismatch')
    if not isinstance(row.get('survived_day'), bool):
        raise ValueError('Missing survived_day')
    return obj

def accepted(job, kind, seed, sig):
    marker = job / 'accepted.json'
    if not marker.exists():
        return None
    entry = read(marker)
    if entry.get('signature') != sig or entry.get('status') != 'complete':
        raise RuntimeError('完成标记不匹配：' + str(job))
    result = job / entry['result']
    if digest(result) != entry.get('sha256'):
        raise RuntimeError('已完成结果内容发生变化：' + str(result))
    return validate_single(result, kind, seed)

def stop_child(proc):
    # Signal only the subprocess group created for this attempt, never all Java/WSL processes.
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(timeout=25)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()

def run_episode(repo, dest, kind, seed, sig, record, retries):
    job = dest / 'raw' / kind / ('seed_' + str(seed))
    job.mkdir(parents=True, exist_ok=True)
    if accepted(job, kind, seed, sig) is not None:
        print('[SKIP 已完成] {} seed={}'.format(kind, seed), flush=True)
        return
    existing = [int(p.name.split('_')[1]) for p in job.glob('attempt_*') if p.name.split('_')[1].isdigit()]
    start_number = max(existing + [0]) + 1
    for offset in range(retries + 1):
        attempt = job / ('attempt_{:03d}'.format(start_number + offset)); attempt.mkdir()
        result_path = attempt / 'result.json'
        command = [sys.executable, '-u', str(repo / 'scripts/mcrl.py'), 'eval',
                   '--env', 'minerl', '--agent', kind, '--task', 'survive_day',
                   '--action-repeat', '1', '--pov-size', '64', '--workers', '1',
                   '--seeds', str(seed), '--device', 'cpu',
                   '--run', str(attempt / 'course_run'), '--out', str(result_path)]
        if record:
            command.append('--record')
        event = {'signature': sig, 'tool_sha256': digest(__file__), 'agent': kind, 'seed': seed, 'started_at': now(),
                 'command': command, 'status': 'running', 'record': record}
        write(attempt / 'attempt.json', event)
        print('[START] {} seed={} attempt={}'.format(kind, seed, start_number + offset), flush=True)
        env = dict(os.environ)
        env.update(PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', LP_NUM_THREADS='2')
        t0 = time.monotonic()
        with (attempt / 'console.log').open('w', encoding='utf-8') as log:
            proc = subprocess.Popen(command, cwd=str(repo), stdout=log, stderr=subprocess.STDOUT,
                                    env=env, start_new_session=True)
            try:
                last = 0.0
                while proc.poll() is None:
                    if time.monotonic() - last >= 30:
                        last = time.monotonic()
                        progress_path = attempt / 'course_run' / 'progress' / ('{}_seed{}.json'.format(kind, seed))
                        try:
                            progress = read(progress_path)
                            label = 'ticks={} life={} food={}'.format(progress.get('survival_steps'), progress.get('life'), progress.get('food'))
                        except (OSError, ValueError):
                            label = '等待游戏启动或首个进度记录'
                        print('  [{} {}] {} wall={:.0f}s'.format(kind, seed, label, time.monotonic()-t0), flush=True)
                    time.sleep(1)
                code = proc.returncode
            except KeyboardInterrupt:
                stop_child(proc)
                event.update(status='interrupted', ended_at=now(), wall_seconds=round(time.monotonic()-t0, 2))
                write(attempt / 'attempt.json', event)
                raise
        event.update(exit_code=code, ended_at=now(), wall_seconds=round(time.monotonic()-t0, 2))
        try:
            if code != 0:
                raise RuntimeError('Course eval exited with code {}'.format(code))
            report = validate_single(result_path, kind, seed)
            progress = read(attempt / 'course_run' / 'progress' / ('{}_seed{}.json'.format(kind, seed)))
            if progress.get('done') is not True or 'complete_result' not in progress:
                raise RuntimeError('Missing natural-termination completion evidence')
            event['status'] = 'complete'
            write(attempt / 'attempt.json', event)
            write(job / 'accepted.json', {'signature': sig, 'status': 'complete',
                  'result': str(result_path.relative_to(job)), 'sha256': digest(result_path),
                  'accepted_at': now()})
            row = report['episodes'][0]
            print('[DONE] {} seed={} ticks={} day={}'.format(kind, seed, row['survival_steps'], row['completed_day']), flush=True)
            return
        except (OSError, ValueError, RuntimeError) as e:
            event.update(status='failed', error=str(e)); write(attempt / 'attempt.json', event)
            print('[FAILED] {}。日志：{}'.format(e, attempt / 'console.log'), flush=True)
    raise RuntimeError('本局未完成，不计入正常结果。修复后重跑同一命令可续跑。')

def combine(repo, dest, sig):
    sys.path.insert(0, str(repo))
    from survive_day.scoring import summarize
    reports = {}
    pending = []
    for kind in KINDS:
        originals = []
        for seed in SEEDS:
            report = accepted(dest / 'raw' / kind / ('seed_' + str(seed)), kind, seed, sig)
            if report is None:
                pending.append((kind, seed))
            else:
                originals.append(report)
        if len(originals) == 10:
            rows = [report['episodes'][0] for report in originals]
            combined = summarize(rows)
            combined.update(agent=kind, checkpoint=None, action_repeat=1, pov_size=64,
                            env_kind='minerl', evaluation_protocol='official_seeds',
                            water_guard=False, death_causes=dict(Counter(r['death_cause'] for r in rows if r.get('death_cause'))),
                            provenance_signature=sig,
                            aggregation='Original course eval per fixed seed; original course scoring.summarize')
            write(dest / (kind + '.json'), combined); reports[kind] = combined
    if pending:
        print('已完成 {}/30 局；待完成：{}'.format(30-len(pending), pending), flush=True)
        return None
    return reports

def artifacts(dest, reports):
    fields = ['agent','seed','survival_steps','completed_day','life','food','death_cause','wall_seconds']
    with (dest / 'per_seed.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for kind in KINDS:
            for row in reports[kind]['episodes']:
                writer.writerow({key: kind if key == 'agent' else row.get(key) for key in fields})
    summary = []
    for kind in KINDS:
        report = reports[kind]
        summary.append({'agent': kind, 'median_survival_steps': report['median_survival_steps'],
                        'completed_day_count': report['completed_day_count'], 'episodes': 10,
                        'success_rate': report['completed_day_count']/10,
                        'episode_wall_seconds': round(sum(r['wall_seconds'] for r in report['episodes']), 2)})
    write(dest / 'summary.json', summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].bar(KINDS, [r['median_survival_steps'] for r in summary], color=['#78909c','#4682b4','#ed9c43'])
    axes[0].set(title='Median survival ticks', ylim=(0,24000), ylabel='Game ticks')
    axes[1].bar(KINDS, [r['success_rate'] for r in summary], color=['#78909c','#4682b4','#ed9c43'])
    axes[1].set(title='Completed-day rate (10 seeds)', ylim=(0,1), ylabel='Fraction')
    for kind in KINDS:
        axes[2].plot(range(10), [r['survival_steps'] for r in reports[kind]['episodes']], marker='o', label=kind)
    axes[2].set(title='Per-seed survival', ylim=(0,24000), ylabel='Game ticks')
    axes[2].set_xticks(range(10)); axes[2].set_xticklabels(SEEDS, rotation=55); axes[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(dest / 'baseline_comparison.png', dpi=180); plt.close(fig)
    cfg = read(dest / 'manifest.json')
    lines = ['# 三个公共基线实验报告', '', '状态：30/30真实游戏局已正常结束并通过校验。', '',
             '## 配置与源码', '', '- 仓库：' + cfg['protocol']['source']['repository'],
             '- 提交：`' + cfg['protocol']['source']['commit'] + '`',
             '- 任务：survive_day；64×64；action_repeat=1；每次1个Minecraft实例。',
             '- 固定种子：' + '、'.join(map(str, SEEDS)) + '。',
             '- 未启用额外避险，未修改课程环境、任务或动作掩码。',
             '- JSON按逐局原版eval输出、用课程原版summarize汇总。', '',
             '## 三基线对比', '', '|基线|中位存活刻数|完成一天|成功率|游戏评测墙钟秒数|', '|---|---:|---:|---:|---:|']
    for row in summary:
        lines.append('|{agent}|{median_survival_steps:.1f}|{completed_day_count}/10|{success_rate:.0%}|{episode_wall_seconds:.1f}|'.format(**row))
    lines += ['', '![基线对比](baseline_comparison.png)', '', '## 逐种子结果', '',
              '|基线|种子|存活刻数|全天完成|最终生命|最终饥饿|死因|', '|---|---:|---:|---|---:|---:|---|']
    for kind in KINDS:
        for r in reports[kind]['episodes']:
            lines.append('|{}|{}|{}|{}|{}|{}|{}|'.format(kind,r['seed'],r['survival_steps'],r['completed_day'],r['life'],r['food'],r.get('death_cause') or '无死亡分类'))
    ranked = sorted(summary, key=lambda x: x['median_survival_steps'], reverse=True)
    lines += ['', '## 数据解释', '',
              '- 本轮中位存活刻数最高的基线为 {}（{:.1f}刻）；这只是本轮固定10种子的结果。'.format(ranked[0]['agent'],ranked[0]['median_survival_steps']),
              '- noop为空操作；daytime为组内既定白天采木合成脚本；random_macro在课程合法宏动作中均匀采样。',
              '- 这些基线不含神经网络训练，不能用来单独证明主模型的学习效果；组长需用同一口径加入主策略结果。',
              '- 死因沿用课程启发式分类，不能等同逐帧人工鉴定。全天完成采用存活至少23800刻且角色仍存活的规则。',
              '- 存活图的纵轴为游戏刻数；墙钟耗时单列，两者不能混用。', '', '## 异常与重跑', '']
    count = 0
    attempt_seconds = 0.0
    for f in sorted((dest / 'raw').glob('*/*/attempt_*/attempt.json')):
        e = read(f)
        attempt_seconds += e.get('wall_seconds', 0.0)
        if e['status'] != 'complete':
            count += 1
            lines.append('- `{}`：{}；{}。该尝试不计入正常结果。'.format(f.relative_to(dest), e['status'], e.get('error','用户中断或未正常结束')))
    if not count:
        lines.append('- 没有记录到失败或中断尝试。')
    lines.append('- 所有已记录尝试的累计墙钟耗时（包括失败与中断）：{:.1f}秒；不包括两次运行之间的空闲时间。'.format(attempt_seconds))
    lines += ['', '原始逐局JSON、进度、完整日志和重跑记录保存在raw/；源码散列与环境信息见manifest.json和environment.json。', '']
    (dest / 'BASELINE_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print('报告和图表已生成：' + str(dest / 'BASELINE_REPORT.md'), flush=True)

def smoke(repo, output, real):
    sys.path.insert(0, str(repo))
    from mc_rl.agents import DaytimeScript, RandomMacroAgent
    from mc_rl.features import snapshot
    rows = []
    for kind in KINDS:
        if real:
            from survive_day import make_env
            env = make_env(1002, action_repeat=1, strip_reward=True, resolution=(64,64))
        else:
            from mc_rl.mock_env import MockSurviveEnv
            env = MockSurviveEnv(seed=1002, action_repeat=1, privileged=False, max_episode_steps=256)
        agent = DaytimeScript() if kind == 'daytime' else RandomMacroAgent(seed=1002) if kind == 'random_macro' else None
        try:
            obs = env.reset()
            assert obs['pov'].shape == (64,64,3)
            info = {}
            for step in range(24 if real else 256):
                action = agent(obs, env) if agent else env.action_space.no_op()
                obs, reward, done, info = env.step(action)
                assert reward == 0 if real else True
                if done:
                    break
            rows.append({'agent':kind,'short_diagnostic_only':True,'environment':'minerl' if real else 'mock',
                         'seed':1002,'observed_steps':info.get('survival_steps'),
                         'life':snapshot(obs).get('life'),'status':'passed'})
        finally:
            env.close()
    write(output, {'not_official_results':True,'checks':rows,'at':now()})
    print('REAL_SMOKE_OK' if real else 'MOCK_SMOKE_OK', output)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['doctor','smoke-mock','smoke-real','run','summarize','package'])
    p.add_argument('--repo', required=True)
    p.add_argument('--out')
    p.add_argument('--agents', nargs='+', choices=KINDS, default=list(KINDS))
    p.add_argument('--retries', type=int, default=1)
    p.add_argument('--record', action='store_true', help='Optional: record all 30 episodes; consumes considerable space')
    a = p.parse_args()
    repo = Path(a.repo).expanduser().resolve()
    dest = Path(a.out).expanduser().resolve() if a.out else repo / 'results' / ('public_baselines_ar1_' + PIN[:7])
    dest.mkdir(parents=True, exist_ok=True)
    if a.command == 'doctor':
        data = inspect(repo)
        write(dest / 'environment.json', data)
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0 if data['ready'] else 2
    source_check(repo)
    if a.command in ['smoke-mock','smoke-real']:
        if a.command == 'smoke-real':
            check_environment(repo, dest)
            sys.path.insert(0, str(repo))
            from mc_rl.display import ensure_display
            ensure_display()
        smoke(repo, dest / (a.command + '.json'), a.command == 'smoke-real')
        return 0
    import fcntl
    run_lock = (dest / '.execution.lock').open('a')
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('此结果目录已有运行任务，请勿重复启动。')
    cfg = protocol(repo)
    sig = signature(cfg)
    manifest_path = dest / 'manifest.json'
    if manifest_path.exists():
        manifest = read(manifest_path)
        if manifest.get('signature') != sig:
            raise RuntimeError('当前源码、环境或工具与已有结果不一致，请使用新的--out目录，不能混用。')
    else:
        manifest = {'created_at':now(),'signature':sig,'protocol':cfg,'execution_tool_sha256':digest(__file__)}
        write(manifest_path, manifest)
    if a.command == 'run':
        check_environment(repo, dest)
        for kind in a.agents:
            for seed in SEEDS:
                run_episode(repo, dest, kind, seed, sig, a.record, a.retries)
    reports = combine(repo, dest, sig)
    if reports is None:
        return 3
    artifacts(dest, reports)
    if a.command == 'package':
        target = dest.parent / (dest.name + '_handoff.zip')
        hashes = {}
        for f in sorted(dest.rglob('*')):
            if f.is_file() and f.name != 'SHA256SUMS.json':
                hashes[str(f.relative_to(dest))] = digest(f)
        write(dest / 'SHA256SUMS.json', hashes)
        with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
            for f in sorted(dest.rglob('*')):
                if f.is_file():
                    z.write(f, dest.name + '/' + str(f.relative_to(dest)))
            for f in sorted(HERE.iterdir()):
                if f.is_file() and f.suffix in ('.py','.json','.sh','.md'):
                    z.write(f, dest.name + '/reproduction_tools/' + f.name)
        print('HANDOFF_READY=' + str(target), flush=True)
    return 0

if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\n已中断；已完成的局已保留。修复或恢复后运行同一命令续跑。', file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print('ERROR: {}: {}'.format(type(e).__name__,e), file=sys.stderr)
        sys.exit(1)
