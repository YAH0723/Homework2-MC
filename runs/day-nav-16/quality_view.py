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
        row = next((r for r in rows if condition(r, r["audit"].get("navigation") or {})), None)
        if row:
            pins.append([key, label, 'run/'+folder.name, row['row'], hint])
    pin("start", "出生", lambda r,n:r["row"]==0,"从第一个决策开始。橙圈是树木线索或当前导航目标。")
    pin("near","换到近树",lambda r,n:n.get("release")=="nearer_log","当前看到的原木明显更近，切换到这里。")
    pin("gap","微调后清叶",lambda r,n:n.get("replan")=="clear_aim_gap" and r["executed"]=="mine_hold","下一次调整会回到之前被树叶挡住的角度，先清一层叶片。")
    pin("aim","先瞄树干",lambda r,n:n.get("replan")=="aim_trunk","准星碰到叶子，但视野仍有树干露出，先调整角度。")
    pin("prey","近距离对准",lambda r,n:n.get("replan")=="aim_animal","已能看见近处猎物，先用相机对准。")
    pin("search","开始地表找煤",lambda r,n:"coal_heading" in n,"蓝色箭头是找煤的大方向，黄色虚线是这一步的落脚路线。")
    pin("loop","绕回后改向",lambda r,n:n.get("coal_redirect")=="coal_loop","已经走了很远，又回到了刚搜过的区域，换一个大方向。")
    pin("stalled","受阻换方向",lambda r,n:n.get("coal_redirect")=="coal_blocked","长时间没有离开原地，重新选方向。")
    pin("cliff","靠近石壁",lambda r,n:n.get("replan")=="approach_stone","视野中发现连片石壁，先确认靠近的路线。")
    pin("ore","发现煤矿",lambda r,n:r["audit"].get("day_reason")=="exposed_ore","教师开始尝试采集可见的煤矿。")
    pin("probe","试挖石壁",lambda r,n:r["audit"].get("day_reason")=="probe_stone" and r["executed"]=="mine_hold","朝准星下确认的石块短按采集。")
    pin("cross","主动过水",lambda r,n:n.get("replan")=="cross_water","环视后没有步行出口，尝试经过已经看见的水面。")
    entries=[r["row"] for r in rows if r["audit"]["water_escape"] and (not r["row"] or not rows[r["row"]-1]["audit"]["water_escape"])]
    for num,k in enumerate(entries[1:5],2):
        pin(f"wet{num}",f"第 {num} 次入水",lambda r,n:r["row"]==k,"核对位置、空气与实际位移。")
    pin("wet","水中脱困",lambda r,n:r["audit"].get("water_escape"),"教师开始水中脱困，检查空气、坐标与目标位置。")
    pin("inspect","检查岸壁",lambda r,n:n.get("replan") in ("inspect_support","inspect_bank","aim_bank"),"检查落脚点和头顶空间。")
    pin("cut","挖岸上层",lambda r,n:n.get("replan")=="cut_bank" and r["executed"]=="mine_hold","准星对着上层，观察它是否消失。")
    pin("climb","尝试登阶",lambda r,n:n.get("replan")=="climb_step","已经观察到台阶，检查接下来的坐标变化。")
    pin("dry","离水确认",lambda r,n:r["row"]>0 and rows[r["row"]-1]["audit"]["water_escape"] and not r["audit"]["water_escape"],"教师结束水域脱困，查看是否重新在陆地上移动。")
    pin("recover","追踪最后目击点",lambda r,n:r["audit"]["day_reason"] in ("reach_last_sighting","check_last_sighting","scan_last_sighting","check_nearby"),"猎物暂时离开视野，教师仍记着最后的位置。")
    pin("eat","实际进食",lambda r,n:r["executed"]=="eat" and r["after"]["food"]>r["before"]["food"],"核对食物与饥饿值变化。")
    pin("torch","合成火把",lambda r,n:r["after"]["torch"]>r["before"]["torch"],"火把库存增加。")
    pin("scan","受阻找出口",lambda r,n:n.get("replan")=="scan_bank","水中前跳后水平位移太小，放弃旧方向，转身找出口。")
    pin("exit","切换脱困方向",lambda r,n:n.get("replan")=="new_water_lane","沿重新观察后选出的方向尝试离水。")
    pin("clear","短按清叶",lambda r,n:n.get("clear_leaf") and r["executed"]=="mine_hold","清一层后重新看准星。比较左右画面和射线命中的方块。")
    pin("stock","达到 15 根",lambda r,n:r["after"]["log"]>=15 and r["before"]["log"]<15,"核对执行前后的原木库存。")
    pin("packed","收回工作台",lambda r,n:r['executed']!="craft_table" and r['after']['crafting_table']>r['before']['crafting_table'],"拆除后，工作台已重新入包。")
    pin("placed","放好工作台",lambda r,n:r["executed"]=="place_table" and r["after"]["table_near"] and r["before"]["crafting_table"]>r["after"]["crafting_table"],"库存减少，身旁出现工作台。")
    pin("craft","首次做木板",lambda r,n:r["executed"]=="craft_planks" and r["after"]["planks"]>r["before"]["planks"],"执行后背包中的木板实际增加。")
    visible=[r["row"] for r in rows if r["audit"]["day_reason"]=="pursue_prey"]
    gaps=[(b-a,a,b) for a,b in zip(visible,visible[1:]) if b-a>=50 and all(r['audit']['day_stage']=="food" for r in rows[a:b])]
    if gaps:
        _,last,new=max(gaps)
        pin("lastlook","追丢前",lambda r,n:r["row"]==last,"长时间失去目标前的最后一次可见记录。")
        pin("found","再次看见猎物",lambda r,n:r["row"]==new,"重新看见同类动物，实体记录不能证明是同一只。")
    pin("lost","离开视野后",lambda r,n:n.get("age",0)>=800 and r["audit"]["day_stage"]=="food","最后一次看到目标已过去至少 800 刻，核实是否找回猎物。")
    pin("shelterstart","转入庇护",lambda r,n:r["audit"]["day_reason"] in ("dry_site_before_dusk","find_dry_site","daylight_budget","continue_shaft"),"对照时间与背包变化。")
    pin("hunt","途中遇到动物",lambda r,n:r["audit"].get("day_reason") in ("pursue_prey","collect_meat","daylight_food_opportunity"),"视野中出现动物或掉落的肉。")
    pin("resume","恢复找煤",lambda r,n:r["row"]>0 and rows[r["row"]-1]["audit"]["day_stage"]=="food" and "coal_heading" in n,"从当前位置继续按找煤方向探索。")
    pin("strike","首次挥剑",lambda r,n:r["executed"]=="attack","是否捡到肉以背包为准。")
    pin("loot","捡到肉",lambda r,n:r["after"]["meat"]>r["before"]["meat"],"对照执行前后的肉类数量。")
    pin("hurt","封顶后首次受伤",lambda r,n:r["before"]["sealed"] and r["after"]["life"]<r["before"]["life"],"看生命值与实际位移。")
    pin("fatal","生命降至零",lambda r,n:r["before"]["life"]>0 and r["after"]["life"]<=0,"对照角色坐标、生命值与动作。")
    pin("cow","再次遇到动物",lambda r,n:n.get("entity")=="Cow" and r["audit"]["day_reason"]=="pursue_prey","观察庇护时间与追猎的切换。")
    pin("abandon","解除追猎锁定",lambda r,n:n.get("hunt_lost"),"目标丢失或长时间无进展，观察下一步的任务。")
    pin("drop","等待落稳",lambda r,n:r["audit"]["day_reason"]=="settle_shaft","核对前后高度。")
    pin("dignext","短挖",lambda r,n:r["audit"]["day_reason"]=="short_dig","挖 8 刻后重新观察。")
    pin("reject","放弃危险位置",lambda r,n:n.get("unsafe_shaft"),"出现安全风险，尝试重选庇护点。")
    pin("inspectwalls","检查侧墙",lambda r,n:"shaft_walls" in n and len(n["shaft_walls"])<8,"检查 4 个方向、2 个高度。")
    pin("recheck","尝试封顶",lambda r,n:r["executed"]=="seal_above","放置动作与封顶确认分别记录。")
    pin("roof","确认屋顶",lambda r,n:n.get("roof_checked"),"检查到新的放置记录和上方实心方块。")
    pin("seal","封顶计数增加",lambda r,n:r["after"]["sealed"]>r["before"]["sealed"],"核对头顶封闭和材料消耗。")
    pin("leaf","锁定树叶",lambda r,n:n.get("tree_kind")=="leaves","只把这格树叶用作靠近的线索。")
    pin("lock","锁定树干",lambda r,n:n.get("tree_kind")=="log" and n.get("tree_source")=="visible","橙圈标记已选中的原木位置。")
    pin("memory","沿用记忆",lambda r,n:n.get("tree_source")=="memory","当前视野里没看到锁定的那一格，坐标来自此前的观察。")
    pin("jump","直行起跳",lambda r,n:n.get("mode")=="direct" and r["executed"]=="forward_jump","对照执行前后的高度和落脚点。")
    pin("route","局部寻路",lambda r,n:n.get("mode")=="local_astar","这一拍调用局部 A*，黄线表示有记录的计划路线。")
    pin("curve","边走边转",lambda r,n:r["executed"].startswith("walk_turn_"),"紫色短线为动作后的朝向。")
    pin("chop","对准原木砍伐",lambda r,n:r["executed"]=="chop" and (r["audit"].get("ray") or {}).get("type")=="log","看准星和原木库存的变化。")
    pin("wood","原木入包",lambda r,n:r["after"]["log"]>r["before"]["log"],"这一拍执行后，背包中的原木数量增加。")
    pin("end","最后一步",lambda r,n:r["row"]==rows[-1]["row"],"右图是最后一次动作后的画面。")
    first = next((r["row"] for r in rows if r["executed"]=="attack"), None)
    if first is not None:
        pin("afterhunt","攻击后继续找煤",lambda r,n:r["row"]>first and "coal_heading" in n,"看挥剑后的背包与搜索方向。")
    import itertools
    blocks=[list(group) for yes,group in itertools.groupby(rows,lambda x:x["executed"].startswith("turn_")) if yes]
    segment=max(blocks,key=len,default=[])
    if len(segment)>=15:
        begin,end=segment[0]["row"],segment[-1]["row"]
        pin("turns","连续转向",lambda r,n:r["row"]==begin,f"这里开始连续转向 {len(segment)} 次。")
        pin("leave","结束连续转向",lambda r,n:r["row"]==end+1,"看第一步非转向动作。")
        for extra in blocks:
            if extra is segment or len(extra)<15:continue
            start, finish = extra[0]["row"],extra[-1]["row"]+1
            pin("turns2","换址时再次连转",lambda r,n:r["row"]==start,f"在寻找下一处庇护位置时又连续转向 {len(extra)} 次。")
            pin("leave2","第二段转向结束",lambda r,n:r["row"]==finish,"下一步是否真正离开原地？")
            break
    return pins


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

