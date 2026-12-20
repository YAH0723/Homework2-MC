"""Read-only consistency audit of one closed 128px teacher episode, using the matching 33-action source."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mc_rl.features import (APPENDED_MEAT_ITEMS, EXTRA_NAMES, MEAT_ITEMS,
                            VECTOR_HAND_ITEMS, VECTOR_INVENTORY_ITEMS, VECTOR_NAMES,
                            core_vector_size, vector_size)
from mc_rl.macros import MACROS, action_mask
from mc_rl.tasks import TASKS, TASK_INDEX, TaskTracker, get_task, sealed
from survive_day.constants import EVAL_SEEDS


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_json(text):
    def reject(value):
        raise ValueError('JSON 非有限数值 ' + value)
    return json.loads(text, parse_constant=reject)


def check_view(folder, summary, trace, frames, masks):
    # Match deduplication order in viewer.py, without decoding PNGs during capture.
    page = (folder/'REVIEW.html').read_bytes()
    start = page.index(b'const images=') + len(b'const images=')
    mid = page.index(b', data=', start)
    end = page.index(b';\nconst $', mid)
    data = read_json(page[mid+len(b', data='):end])
    images = read_json(page[start:mid])
    require(all(s.startswith('iVBORw0KGgo') and len(s) % 4 == 0 for s in images),
            '回放图片字段错误')
    for k in ('task', 'seed', 'steps', 'ticks', 'status'):
        require(data[k] == summary[k], '回放字段 ' + k)
    ep = summary['episode']
    require(data['size'] == 128 and data['success'] == ep['success']
            and data['score'] == ep['score'] and data['macros'] == list(MACROS), '回放元数据')
    require(len(data['refs']) == len(data['trace']) == len(trace), '回放帧数')
    unique = {}
    for i, (frame, a, b, j) in enumerate(zip(frames, trace, data['trace'], data['refs'])):
        expected = unique.setdefault(hashlib.sha256(frame).digest(), len(unique))
        require(type(j) is int and j == expected, f'回放帧引用 {i}')
        require(all(a[k] == b[k] for k in ('ticks','macro','score','newly','hand'))
                and all(round(a[k],4) == b[k] for k in ('life','food','x','y','z','pitch','yaw')),
                f'回放时序 {i}')
        if i:
            require(b['legal'] == np.flatnonzero(masks[i-1]).tolist(), f'回放掩码 {i}')
    require(len(images) == len(unique), '回放去重后帧数')
    return len(unique)


def check_vectors(vec, trace, masks, task, legacy_pick):
    # Validate all replay-visible scalar fields and reconstruct the stored, unpruned teacher mask.
    start = trace[0]
    for s in trace:
        s['dist'] = math.hypot(s['x']-start['x'], s['z']-start['z'])
    for j, (key, scale) in enumerate(VECTOR_NAMES):
        if key in start:
            expected = np.clip([s[key]/scale for s in trace[:-1]], -4, 4)
            require(np.allclose(vec[:, j], expected, atol=1e-6), '执行前向量 ' + key)
    yaw = np.radians([s['yaw'] for s in trace[:-1]])
    j = len(VECTOR_NAMES)
    require(np.allclose(vec[:, j:j+2], np.column_stack((np.sin(yaw), np.cos(yaw))), atol=1e-6),
            '执行前朝向')
    j += 2
    z = j + len(VECTOR_INVENTORY_ITEMS)
    core = core_vector_size()
    ext = core + len(EXTRA_NAMES)
    expected = np.eye(len(TASKS))[TASK_INDEX[task.name]]
    require((vec[:, core-len(TASKS):core] == expected).all() and
            (vec[:, ext:-len(APPENDED_MEAT_ITEMS)] == 0).all(), '任务 one-hot')
    inv = np.column_stack((vec[:, j:z], vec[:, -len(APPENDED_MEAT_ITEMS):]))
    items = VECTOR_INVENTORY_ITEMS + APPENDED_MEAT_ITEMS
    nums = np.expm1(inv.astype(np.float64)*3)
    require((nums >= 0).all() and np.allclose(nums, np.rint(nums), atol=1e-5), '背包数值')
    hands = np.eye(len(VECTOR_HAND_ITEMS))
    for i, s in enumerate(trace[:-1]):
        hand = s['hand'] if s['hand'] in VECTOR_HAND_ITEMS else 'other'
        require(np.array_equal(vec[i,z:z+len(hands)], hands[VECTOR_HAND_ITEMS.index(hand)]),
                f'执行前手持 {i+1}')
        bag = dict(zip(items, np.rint(nums[i]).astype(int)))
        require(all(s[k] == bag[k] for k in items if k in s)
                and sum(bag[k] for k in MEAT_ITEMS) == s['meat'], f'执行前库存 {i+1}')
        state = dict(s, **bag)
        state['raw_meat'] = sum(bag[k] for k in MEAT_ITEMS if not k.startswith('cooked_'))
        state['furnace_near'] = vec[i,ext-1]
        expected_mask = action_mask(state)
        # Before the pick toggle was added, an already held pick could not be selected.
        if legacy_pick:
            expected_mask[MACROS.index('equip_pickaxe')] = (
                state['wooden_pickaxe'] >= 1 and state['hand'] != 'wooden_pickaxe')
        require(np.array_equal(expected_mask, masks[i]), f'执行前掩码 {i+1}')


def check_steps(folder, out, summary, trace, actions, task):
    ep = summary['episode']
    n = len(actions)
    ds, rows = [[read_json(s) for s in (folder/name).read_text().splitlines()]
                for name in ('decisions.jsonl','actions.jsonl')]
    require(len(ds) == len(rows) == n, '决策日志行数')
    require(trace[0]['ticks'] == 0 and trace[0]['macro'] == 'reset', '初始帧')
    initial = (summary['initial_food'], summary['initial_saturation'])
    require(initial == (trace[0]['food'], trace[0]['saturation']), '出生状态')
    if task.name == 'eat':
        require(initial == (18, 0), '进食出生状态')
    require((trace[-1]['ticks'], trace[-1]['food'], trace[-1]['life']) ==
            (ep['survival_steps'], ep['food'], ep['life']), '终局状态')

    # Replay the official milestone checks only. No reward comparison or inferred XP events.
    # The ten core tasks never require XP or raw vs cooked counts. These aren't in trace.
    tracker = TaskTracker(task)
    mem = SimpleNamespace(ticks=0, sealed=0)
    tracker.start(dict(trace[0], xp=0, raw_meat=0, cooked=0), mem)
    marks = {}
    evidence = set()
    goal_step = None
    for i, (a, b, d, row, op) in enumerate(zip(trace, trace[1:], ds, rows, actions), 1):
        t = b['ticks']
        require(t > a['ticks'] and b['macro'] == op and
                row == [i, a['ticks'], op, t, b['newly'], b['log'], b['life'], b['food']],
                f'动作日志 {i}')
        require((d['step'], d['start'], d['action'], d['ticks'], d['newly']) == tuple(row[:5])
                and d['teacher_class'] == summary['teacher_class']
                and all(b[k] == d[k] for k in ('hand','life','food','saturation','air','y'))
                and all(b[k] == v for k, v in d['bag'].items())
                and all(d[k+'_before'] == a[k] for k in ('food','air','saturation','y')),
                f'决策时间或状态 {i}')
        alive = not (i == n and ep['died'])
        mem.ticks, mem.sealed = t, b['sealed']
        require(b['sealed'] == a['sealed'] or
                (op == 'seal_above' and b['sealed'] == a['sealed']+1), f'封顶记忆 {i}')
        state = dict(b, xp=0, raw_meat=0, cooked=0, alive=float(alive))
        _, newly = tracker.update(state, op, t-a['ticks'], final=(i == n))
        require(set(newly) == set(b['newly']) and len(newly) == len(b['newly'])
                and tracker.score == b['score'], f'复算里程碑或得分 {i}')
        if task.success_key in newly:
            goal_step = i
        if b['dist'] >= 32 and task.name == 'explore':
            marks.setdefault('离出生点32格', i)
        if b['log'] > a['log']:
            marks.setdefault('原木入包', i)
        if tracker.collected.get('log',0) >= 3 and task.name == 'wood':
            marks.setdefault('累计3根', i)
        if b['meat'] > a['meat']:
            marks.setdefault('肉入包', i)
        if b['coal'] > a['coal']:
            marks.setdefault('煤入包', i)
        for action, key, title in (
                ('craft_planks','planks','木板'), ('craft_table','crafting_table','工作台'),
                ('craft_sword','wooden_sword','木剑'), ('craft_pickaxe','wooden_pickaxe','木镐'),
                ('craft_torch','torch','制火把')):
            if op == action and b[key] > a[key]:
                marks.setdefault(title, i)
                evidence.add(action)
        if alive and op == 'place_table' and b['crafting_table'] < a['crafting_table']:
            marks.setdefault('放工作台', i)
            evidence.add(op)
        if alive and op == 'place_torch' and b['torch'] < a['torch']:
            marks.setdefault('放火把', i)
        if alive and op == 'eat' and a['hand'] in MEAT_ITEMS and (
                b['meat'] < a['meat'] or b['food'] > a['food']):
            marks.setdefault('进食', i)
            evidence.add(op)
        if op == 'dig_down' and b['y'] < a['y']:
            marks.setdefault('下挖', i)
        if sealed(tracker):
            marks.setdefault('井内封顶', i)
        if 'night' in newly:
            marks.setdefault('活到16000刻', i)
        if 't24000' in newly:
            marks.setdefault('活到23800刻', i)
    if ep['died']:
        marks['死亡'] = n
    require(tracker.done == ep['milestones'] and tracker.achieved == ep['achievements']
            and tracker.score == ep['score'] and tracker.success == ep['success']
            and tracker.complete == ep['full_chain'], '官方结算不一致')
    for k in ('log','planks','stick','crafting_table','wooden_sword','wooden_pickaxe',
              'meat','dirt','coal','cobblestone','torch'):
        require(tracker.collected.get(k,0) == ep['collected'].get(k,0), '累计入包 ' + k)
    require(math.isclose(tracker.max_dist, ep['max_dist'])
            and math.isclose(tracker.shaft_depth, ep['shaft_depth']), '移动距离或井深')
    alive_end = not ep['died'] and ep['life'] > 0
    proof = {
        'explore': tracker.max_dist >= 32, 'wood': tracker.collected['log'] >= 3,
        'craft': 'place_table' in evidence, 'tools': 'craft_pickaxe' in evidence,
        'hunt': tracker.collected['meat'] >= 1, 'eat': 'eat' in evidence,
        'shelter': '井内封顶' in marks, 'torch': 'craft_torch' in evidence,
        'nightfall': alive_end and 'night' in tracker.done,
        'survive_day': alive_end and 't24000' in tracker.done,
    }[task.name]
    out.update(success=tracker.success, success_key=task.success_key, success_step=goal_step,
               full_chain=tracker.complete, died=ep['died'], alive_end=alive_end,
               evidence=bool(proof), marks=[[k, v] for k, v in marks.items()],
               reason='' if tracker.success and proof else (
                   '未达到任务成功里程碑' if not tracker.success else
                   '达标后死亡' if task.name in ('nightfall','survive_day') and not alive_end
                   else '缺少目标动作结果证据'))


def check(folder: Path):
    out = dict(verified=False, valid=False, active=0, marks=[], error='')
    try:
        folder = Path(folder)
        s = read_json((folder/'summary.json').read_text())
        ep, seed, n = s['episode'], s['seed'], s['steps']
        task = get_task(s['task'])
        require(s['status']=='complete' and s['native']==128 and s['action_repeat']==8
                and task in TASKS and seed not in EVAL_SEEDS and len(MACROS)==33, '采集配置')
        require(n == ep['decisions'] > 0 and s['ticks']==ep['survival_steps']
                and ep['seed']==seed and ep['task']==task.name, '整局标识或步数')
        with np.load(folder/'replays/teacher.npz', allow_pickle=False) as z:
            frames, meta = z['frames'], read_json(str(z['meta']))
        trace = meta['trace']
        require(meta['seed']==seed and meta['episode']==ep and len(trace)==n+1
                and frames.dtype==np.uint8 and frames.shape==(n+1,128,128,3), '回放原始数据')
        with np.load(folder/'demo.npz', allow_pickle=False) as z:
            vec, masks, labels, groups = (z[k] for k in ('vec','mask','labels','groups'))
            pov = z['pov']
        require(pov.dtype==np.uint8 and np.array_equal(pov, frames[:-1]), '执行前画面')
        del pov
        require(vec.shape==(n,vector_size()) and vec.dtype==np.float32 and
                np.isfinite(vec).all(), '状态向量维度或非有限值')
        require(groups.shape==(n,) and groups.dtype.kind in 'iu' and (groups==seed).all(), '种子分组')
        require(labels.shape==(n,) and labels.dtype.kind in 'iu' and
                ((labels>=0)&(labels<33)).all(), '标签')
        require(masks.shape==(n,33) and masks.dtype==np.bool_ and
                masks[np.arange(n),labels].all(), '动作掩码')
        actions = [MACROS[i] for i in labels]
        require(dict(Counter(actions))==s['actions'], '动作直方图')
        out.update(task=task.name, seed=seed, steps=n,
                   active=n-sum(a==b=='sneak' for a,b in zip(actions, actions[1:])))
        out['legacy_pick'] = s['source'] == 'route3_128_independent'
        check_vectors(vec, trace, masks, task, out['legacy_pick'])
        check_steps(folder, out, s, trace, actions, task)
        out['unique_frames'] = check_view(folder, s, trace, frames, masks)
        out.update(verified=True, valid=out['success'] and out['evidence'])
    except Exception as exc:
        out['error'] = f'{type(exc).__name__}: {exc}'
    return out
