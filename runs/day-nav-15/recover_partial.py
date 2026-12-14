"""Read-only recovery of the interrupted recording, no continuation or score."""
import json, hashlib, numpy as np
from pathlib import Path
d=Path(__file__).resolve().parent
p=d/"run/000-survive_day-86243"
trace=(p/"trace.jsonl").read_bytes()
raw=[json.loads(l) for l in trace.splitlines()]
assert len(raw)==2142 and raw[-1]["after"]["ticks"]==18784 and not raw[-1]["done"]
assert not (p/"result.json").exists() and len(list((p/"raw").glob("*.npz")))==len(raw)+1
points={name:int(r['after']['ticks']) for r in raw for name in r['milestones']}
with np.load(p/'raw'/f'{len(raw):06d}.npz') as last:
    assert last['pov'].shape==(128,128,3) and int(last['groups'])==86243
obj=dict(job=json.loads((p/'job.json').read_text()), stop="interrupted", completed=False, rows=len(raw), trace_sha=hashlib.sha256(trace).hexdigest(), episode=dict(survival_steps=int(raw[-1]["after"]["ticks"]),milestones=points),note="记录因进程中断而停止。最后一张图来自下一次决策前保存的真实观测，未记录的动作不计入。没有实际终局或评分。")
(p/'partial.json').write_text(json.dumps(obj,indent=2,ensure_ascii=False))
for file in ("quality_view.py","narrate.py","stats.py","verify.py","quality_template.html"):
    s=(d.parent/'day-nav-15-full'/file).read_text()
    if file=='quality_view.py':
        s=s.replace("result.json","partial.json")
        s=s[:s.index("    replay = folder")] + """    frames = []
    for j in range(len(trace_rows)+1):
        with np.load(folder/'raw'/f'{j:06d}.npz') as save:
            frames.append(save['pov'])
    frames=np.stack(frames)

""" + s[s.index('    rows = []\n    for i, row in enumerate(trace_rows)'):]
        s=s.replace('最后一步','末次完整记录')
    elif file=='narrate.py':
        s=s.replace("result.json","partial.json").replace('assert rows and rows[-1]["done"]','assert rows and not rows[-1]["done"]')
        s=s.replace("第十五版 · 全天教师实录","第十五版 · 首次录制中断于 18,784 刻").replace("第 15 版 · 全天教师","第 15 版 · 中断实录").replace("本局结束","记录中断").replace("刻结束，生命","刻后记录中断，生命").replace("午夜或最后一步","午夜或中断位置")
    elif file=='stats.py':
        s=s.replace('if R[-1]["done"]:', 'if not R[-1]["done"]:\n    stats["incomplete"]=True')
    elif file=='verify.py':
        s=s.replace('replay=np.load(p/\'replays/teacher.npz\')[\'frames\']', """replay=[]
for j in range(n+1):
    with np.load(p/'raw'/f'{j:06d}.npz') as save:
        replay.append(save['pov'])
replay=np.stack(replay)""").replace("and rows[-1]['done']","and not rows[-1]['done']")
    else:
        s=s.replace('分区找煤与绕圈恢复','首次录制中断于 18,784 刻').replace("const status = result.died ?", "const status = episode.stop==='interrupted' ? '进程中断，未完成' : result.died ?")
    (d/file).write_text(s)
