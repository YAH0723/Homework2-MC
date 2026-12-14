"""Build the offline viewer for a collection of Route 3 episodes."""
import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from mc_rl.features import (APPENDED_MEAT_ITEMS, EXTRA_NAMES, VECTOR_HAND_ITEMS, TABLE_MEMORY_NAMES,
                            VECTOR_INVENTORY_ITEMS, VECTOR_NAMES)
from mc_rl.macros import MACROS
from mc_rl.tasks import ALL_TASK_NAMES, TASK_NAMES
from scripts.export_route3 import downsample
from survive_day.constants import DAY_COMPLETION_STEPS, INVENTORY_ITEMS, MAX_EPISODE_STEPS

HERE = Path(__file__).resolve().parent
VITALS = ('life', 'food', 'saturation', 'air', 'hand', 'ticks', 'sun', 'sky', 'light',
          'x', 'y', 'z', 'yaw', 'pitch', 'sealed', 'table_near', 'stuck', 'alive')
STATE = (*VITALS, *INVENTORY_ITEMS)
FEATURES = (
    *(name for name, _ in VECTOR_NAMES), 'yaw_sin', 'yaw_cos',
    *(f'inventory.{name}' for name in VECTOR_INVENTORY_ITEMS),
    *(f'hand.{name}' for name in VECTOR_HAND_ITEMS),
    *(f'task.{name}' for name in TASK_NAMES), *EXTRA_NAMES,
    *(f'task.{name}' for name in ALL_TASK_NAMES[len(TASK_NAMES):]),
    *(f'inventory.{name}' for name in APPENDED_MEAT_ITEMS), *TABLE_MEMORY_NAMES,
)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def relative(path, root):
    return Path(os.path.relpath(path, root)).as_posix()


def sheets(frames, size, dest, name):
    """Write groups of 64 lossless frames to keep the HTML and file count small."""
    paths = []
    for start in range(0, len(frames), 64):
        grid = np.zeros((size * 8, size * 8, 3), dtype=np.uint8)
        for i, frame in enumerate(frames[start:start + 64]):
            y, x = divmod(i, 8)
            grid[y*size:(y+1)*size, x*size:(x+1)*size] = frame if size == 128 else downsample(frame)
        path = dest / f'{name}-{size}-{start // 64:03d}.png'
        Image.fromarray(grid).save(path)
        paths.append(path)
    return paths


def episode(folder, root, artwork, kept, candidate, world_counts, keep_counts):
    result = json.loads((folder / 'result.json').read_text())
    job = result['job']
    trace = folder / 'trace.jsonl'
    trace_sha = hashlib.sha256(trace.read_bytes()).hexdigest()
    if trace_sha != result['trace_sha']:
        raise ValueError(f'Trace hash mismatch in {folder}')
    trace_rows = read_rows(trace)
    replay = folder / 'replays/teacher.npz'
    with np.load(replay) as data:
        frames = data['frames']
    if len(frames) != len(trace_rows) + 1 or len(trace_rows) != result['rows']:
        raise ValueError(f'Frame count mismatch in {folder}')
    if not np.array_equal(frames[-1], np.load(folder / 'final_pov.npy')):
        raise ValueError(f'Final frame mismatch in {folder}')

    rows = []
    for i, row in enumerate(trace_rows):
        index = kept.get((trace_sha, i))
        action = row['executed']
        world_counts[action] += 1
        with np.load(folder / 'raw' / f'{i:06d}.npz') as data:
            pov, vec, mask = data['pov'], data['vec'], data['mask']
            label = int(data['labels'])
            if (row['row'] != i or int(data['groups']) != job['seed']
                    or vec.shape != (len(FEATURES),) or mask.shape != (len(MACROS),)
                    or not np.array_equal(pov, frames[i])
                    or (row['legal'] and (not 0 <= label < len(MACROS) or not mask[label]
                                         or MACROS[label] != action))):
                raise ValueError(f'Alignment error at {folder}:{i}')
            if index is not None:
                keep_counts[action] += 1
                for name, value in (('pov', pov), ('vec', vec), ('mask', mask), ('labels', label)):
                    np.testing.assert_array_equal(value, candidate[name][index])
            before = [row['before'].get(key) for key in STATE]
            after = [row['after'].get(key) for key in STATE]
            audit = row.get('audit', {})
            rows.append(dict(action=action, keep=index, before=before, after=after,
                             stage=audit.get('day_stage'), reason=audit.get('day_reason'),
                             sight=audit['sight'], sensor=audit['sensor_entities'],
                             nav=audit.get('navigation') or {}, ray=audit.get('ray'), focus=audit.get('search_focus'),
                             milestones=row['milestones'], vec=vec.tolist(),
                             legal=np.flatnonzero(mask).tolist(), label=label))
    tag = f'{folder.parent.name}-{folder.name}'
    return dict(id=relative(folder, root), **job, rows=rows, result=result['episode'],
                stop=result['stop'],
                image={size: [relative(p, root) for p in sheets(frames, size, artwork, tag)]
                       for size in (64, 128)})


def bookmarks(rows, folder):
    pins = []
    def pin(key, label, condition, hint):
        row = next((r for r in rows if condition(r)), None)
        if row:
            pins.append([key, label, 'run/000', row['row'], hint])
    def gain(r, key):
        return r["after"][key] > r["before"][key]
    pin("wood", "自然出生", lambda r: r["row"] == 0, "只在视野里发现新目标。用右方向键查看每次观察、动作和背包变化。")
    pin("extra","多采木料",lambda r:r["audit"]["day_reason"]=="morning_reserve","基本材料已经够用，继续找备用木料。")
    pin("six","第六根木头",lambda r:gain(r,"log") and r["after"]["log"]>=6,"观察合成前后的原木余量。")
    pin("scan","途中巡视",lambda r:r["audit"]["navigation"].get("replan")=="scan_horizon","没有根据远处动物坐标指定巡视方向。")
    pin("animal","发现猎物",lambda r:any(e["name"] in ("Pig","Cow","Sheep","Chicken","Rabbit") for e in r["audit"]["sight"]["entities"]),"按距离、镜头方向和方块遮挡过滤。青色点是通过检测的实体。")
    pin("stock","剩余木材",lambda r:r["executed"]=="craft_pickaxe" and gain(r,"wooden_pickaxe"),
        "检查制作完两件工具后的原木库存，备用原木不提前做成木板。")
    pin("track","开始追猎",lambda r:r["audit"]["navigation"].get("kind")=="animal","比较画面、方向和首次追猎时的距离。")
    pin("lost","丢失目标",lambda r:r["audit"]["navigation"].get("kind")=="last_seen","只能回看最后一次发现的位置，不知道对方现在在哪里。")
    pin("foot","寻找走过的出口",lambda r:r["audit"]["navigation"].get("kind")=="return_trail","沿走过的地点寻找新方向，留意是否真的离开了原区域。")
    pin("clear", "清理工作台位置", lambda r: r["audit"]["day_reason"] == "clear_table_site",
        "刚才未能放下工作台，准星指向近处树叶。下一步再查背包。")
    pin("table","放下工作台",lambda r:r["executed"]=="place_table" and gain(r,"table_near"),
        "看背包里的工作台是否消耗，继续播放查看合成结果。")
    pin("route","局部 A* 路线",lambda r: len(r["audit"]["navigation"].get("path",[])) >= 4,
        "黄虚线是这一步的计划。只执行一个宏动作，再根据实际落脚点重新计算。")
    pin("blocked","遇阻换路",lambda r:r["audit"]["navigation"].get("replan")=="blocked_edge",
        "上次移动不足 0.15 格。这条边暂时禁用，向前后各看几步检查是否真正绕开。")
    from turns import describe
    s=describe(rows,0)
    def where(key,name,step,desc):
        if step is not None:
            pins.append([key,name,'run/000',step,desc])
    where('curve','边走边转',s['first_curve'],'这一拍同时前进与转动镜头。紫色短线表示移动后的朝向。')
    where('continuous','最长连走',s['long_walk'][1],f"连续 {s['long_walk'][0]} 步有有效水平位移，未停下单独转向。")
    where('streak','最长连转',s['longest'][1],f"连续 {s['longest'][0]} 步只发送转向。检查是在调头还是反复改变方向。")
    where('flip','转回原位',s['first_cancel'],'连续两步转向相反，净转角不足 1°、水平移动合计不足 0.2 格。')
    where('detour','绕开障碍',s['first_detour'],'猎物暂时离开视野，先沿此前看过的安全地形绕行。')
    from compare import cycling
    loop = cycling([r for r in rows if r["before"]["ticks"]<10500])
    if loop["n"]:
        pin("loop","重复往返",lambda r:r["row"]==loop["rows"][0],
            f"这段连续 {loop['n']} 步重复经过相同位置，每 {loop['period']} 步一个周期，含实际移动。")
    pin("corner","拐角斜走",lambda r:r["audit"]["navigation"].get("corner"),
        "只对平地末端的两格拐弯尝试斜走。对照方向箭头和蓝色新落点。")
    pin("cycle","同一路段重试",lambda r:r["audit"]["navigation"].get("replan")=="route_cycle",
        "同一目标的同一条边在短时间内被反复走过，暂时跳过该目标。")
    pin("pack","回收工作台",lambda r:r["executed"]!="craft_table" and gain(r,"crafting_table"),
        "制作完工具后工作台重新入包。此事件不算新合成一张。")
    pin("meat","拾取肉类",lambda r:gain(r,"meat"),"肉入包与吃下是两件事。进食还要核对饥饿值上升。")
    pin("eat","实际吃下",lambda r:r["executed"]=="eat" and gain(r,"food") and r["after"]["meat"]<r["before"]["meat"],
        "食物减少且饥饿值上升。")
    pin("coal","瞄准煤矿",lambda r:r["audit"]["day_reason"]=="exposed_ore",
        "检查后续挖掘、拾取煤和合成火把三个独立事件。")
    pin("reserve","物资齐备后",lambda r:r["audit"]["day_reason"] in ("nearby_reserve","survey_terrain","supplies_ready"),
        "对照背包和时刻，检查白天备齐物资后转向了什么任务。")
    pin("outdoor","寻找地面入口",lambda r:r["audit"]["navigation"].get("source")=="surface_memory",
        "位置来自教师自己曾在地面上的观测。检查实际高度和之后是否重新看到天空。")
    pin("avoid","停止视角来回摆动",lambda r:r["audit"]["navigation"].get("replan")=="lost_lock",
        "俯仰方向交替，暂停对这个不稳定目标的跟踪并换方向观察。")
    pin("dig","选择挖掘点",lambda r:r["executed"]=="dig_down","对照 y 坐标、挖出的材料和光照。")
    pin("seal","有效封顶",lambda r:r["executed"]=="seal_above" and gain(r,"sealed"),"")
    pin("light","放置照明",lambda r:r["executed"]=="place_torch" and r["before"]["torch"]>r["after"]["torch"],
        "检查火把数量、光照前后读数，并向后再看两步。")
    pin("end","最后一拍",lambda r:r["row"]==len(rows)-1,"结束时刻和生存状态以动作后读数为准。")
    prefix = "run/"+folder.name
    return [[folder.name.split("-")[-1]+"-"+k, t, prefix, i, h] for k,t,_,i,h in pins]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?', default=HERE)
    args = p.parse_args()
    root = args.root.resolve()
    candidate_dir = root / 'candidate'
    kept = {}
    candidate = None
    if candidate_dir.exists():
        kept = {(row['trace_sha'], row['row']): i
                for i, row in enumerate(read_rows(candidate_dir / 'rows.jsonl'))}
        with np.load(candidate_dir / 'demo-128.npz') as data:
            candidate = dict(data)
    artwork = root / 'viewer-frames'
    artwork.mkdir(exist_ok=True)
    world_counts, keep_counts = Counter(), Counter()
    folders = sorted(p.parent for p in root.glob('*/[0-9]*/result.json'))
    eps = [episode(f, root, artwork, kept, candidate, world_counts, keep_counts) for f in folders]
    if not eps or sum(keep_counts.values()) != len(kept):
        raise ValueError('Missing completed episodes or candidate rows')
    data = dict(episodes=eps, counts=world_counts, kept=keep_counts, state=STATE,
                features=FEATURES, macros=MACROS, day=MAX_EPISODE_STEPS,
                comparison=json.loads((root/'comparison.json').read_text()),
                bookmarks=[mark for f in folders for mark in bookmarks(read_rows(f/'trace.jsonl'),f)],
                completion=DAY_COMPLETION_STEPS)
    html = (HERE / 'quality_template.html').read_text().replace(
        '/*DATA*/', json.dumps(data, separators=(',', ':'), ensure_ascii=False))
    tmp = root / 'QUALITY.tmp'
    tmp.write_text(html)
    tmp.replace(root / 'QUALITY.html')
    print(f'{root.name}: {len(eps)} episodes, {sum(len(e["rows"]) for e in eps)} decisions')


if __name__ == '__main__':
    main()

