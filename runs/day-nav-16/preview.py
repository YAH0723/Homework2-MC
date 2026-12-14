"""Read completed, already logged actions only. Never interact with Minecraft."""
from pathlib import Path
import sys, time, json, base64, io
from collections import deque
from PIL import Image
import numpy as np
d=Path(__file__).resolve().parent
e=Path(sys.argv[1]); p=d/'run/000-survive_day-86243'
names=dict(wood="采木",tools="工作台与工具",food="途中狩猎",coal="找煤",torch="准备火把",meal="进食",shelter="庇护",lighting="照明",wait="等待",daylight="巡视",escape="脱困")
items=dict(log="原木",planks="木板",stick="木棍",crafting_table="工作台",wooden_sword="木剑",wooden_pickaxe="木镐",meat="肉",coal="煤",torch="火把",dirt="泥土",sealed="封顶")
hist=deque(maxlen=7)
offset=0
last=None
with (p/'trace.jsonl').open('rb') as f:
    while True:
        batch=[]
        while True:
            line=f.readline()
            if not line.endswith(b'\n'):
                f.seek(offset)
                break
            offset=f.tell()
            r=json.loads(line);batch.append(r)
            hist.append(f'{r["before"]["ticks"]:5.0f}  {r["executed"]}  {names.get(r["audit"]["day_stage"],"")}')
        if batch:last=batch[-1]
        if (d/'run/interrupted.json').exists(): break
        if not batch and not (last and last["done"] and (e/'NARRATED.html').exists()):
            time.sleep(1)
            continue
        b,a=last["before"],last["after"]
        with np.load(p/'raw'/f'{last["row"]:06d}.npz') as saved:
            buf=io.BytesIO()
            Image.fromarray(saved['pov']).save(buf,format="PNG",compress_level=2)
        summary=[f'生命 {b["life"]:g}　饥饿 {b["food"]:g}　空气 {b["air"]:g}',
            f'原木 {b["log"]:g}　木板 {b["planks"]:g}　木棍 {b["stick"]:g}',
            f'工作台 {b["crafting_table"]:g}　木剑 {b["wooden_sword"]:g}　木镐 {b["wooden_pickaxe"]:g}',
            f'肉 {b["meat"]:g}　煤 {b["coal"]:g}　火把 {b["torch"]:g}',
            '手持 '+items.get(b["hand"],'空手' if b["hand"]=="air" else b["hand"])+('　已封顶' if b["sealed"] else ''),
            f'位置 {b["x"]:.1f}　{b["y"]:.1f}　{b["z"]:.1f}']
        diff=[f'{items[k]} {b[k]:g} → {a[k]:g}' for k in items if a[k]!=b[k]]
        v=dict(done=last["done"],ready=(e/'NARRATED.html').exists(),tick=int(b["ticks"]),row=last["row"]+1,
               state='\n'.join(summary),pov=base64.b64encode(buf.getvalue()).decode(),
               next=names.get(last['audit']['day_stage'],'行动')+'　·　'+last["executed"],
               effect=f'动作后 {int(a["ticks"])} 刻　'+'　'.join(diff),past='\n'.join(hist),
               time=time.strftime('更新于 %H:%M:%S'))
        tmp=e/'.latest.tmp'
        tmp.write_text('frame('+json.dumps(v,ensure_ascii=False)+');')
        try:tmp.replace(e/'latest.js')
        except PermissionError:
            time.sleep(.3)
            continue
        if v['ready']:break
        time.sleep(.85)
