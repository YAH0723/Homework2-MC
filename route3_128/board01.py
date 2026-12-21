"""Read-only queue monitor. A replay is published only after data checks pass."""
import csv, hashlib, html, json, os, shutil, sys, time, traceback
from pathlib import Path
from runner.liveutil import atomic
from capture_version import REFERENCE, batch
from upgrade03 import OLD

base = Path(__file__).resolve().parent
names = dict(zip('explore wood craft tools hunt eat shelter torch nightfall survive_day'.split(),
                 '探索 采木 合成 工具 狩猎 进食 庇护 火把 入夜 全天生存'.split()))
items = dict(zip('log planks stick crafting_table wooden_sword wooden_pickaxe meat cobblestone coal torch'.split(),
                 '原木 木板 木棍 工作台 木剑 木镐 肉 圆石 煤 火把'.split()))
def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''):h.update(b)
    return h.hexdigest()

def mirror(src,dst):
    if src==dst or (dst/'synced.json').exists():return
    hashes={}
    for p in src.rglob('*'):
        if not p.is_file() or p.name.startswith('.'):continue
        rel=p.relative_to(src)
        dest=dst/rel
        dest.parent.mkdir(exist_ok=True,parents=True)
        tmp=dest.with_name('.'+dest.name+'.tmp')
        shutil.copyfile(p,tmp)
        hashes[str(rel)]=digest(p)
        if digest(tmp)!=hashes[str(rel)]:raise IOError(str(dest))
        os.replace(tmp,dest)
    atomic(dst/'synced.json',json.dumps(hashes))

def render(machine,run,target,state):
    target.mkdir(parents=True,exist_ok=True)
    with (base/(machine+'.csv')).open(encoding='utf-8-sig') as f:jobs=list(csv.DictReader(f))
    now=read(run/'now.json')
    cur=read(run/'status.json').get('job',{})
    n=hits=steps=ticks=0
    table=[]; panel=''
    for j in jobs:
        name=j['task']; seed=int(j['seed'])
        rel=Path('demo')/(name+'-'+str(seed))
        folder=run/rel
        line='<tr><td>'+j['order']+'</td><th>'+names[name]+'</th><td>'+str(seed)+'</td><td>'+{'val':'验证','pilot':'首四局','train':'训练候选'}[j['stage']]+'</td>'
        if (folder/'ready.json').is_file():
            s=read(folder/'summary.json'); c=read(folder/'checked.json')
            assert c['verified'] and (name,seed,machine)==(s['task'],s['seed'],s['machine'])
            legacy=s['snapshot']==OLD and s['batch']==f'Team01-{machine}-canopy03'
            assert legacy or (s['snapshot']==REFERENCE and s['batch']==batch(machine))
            motion=read(folder/'motion.json')
            mirror(folder,target/rel)
            n+=1;hits+=int(c['valid']);steps+=s['steps'];ticks+=s['ticks']
            url=rel.as_posix()+'/REVIEW.html#step='
            label='达标' if c['valid'] else ('死亡' if c['died'] else '未达标')
            if legacy:label+=" · 03 留用"
            line+=f'<td><a class="{"ok" if c["valid"] else "bad"}" href="{url}1" target="_blank">{label} · 回放</a></td><td>{s["steps"]:,}</td><td>{s["ticks"]:,}</td><td>{s["episode"]["score"]:g}</td><td>'
            line+=' '.join(f'<a target="_blank" href="{url}{i}">{html.escape(k)}</a>' for k,i in c['marks'])+'</td>'
            tags=[]
            for key,caption in [('hold','连蹲'), ('still','静止'), ('local','局部停留')]:
                count,idx=motion['best'][key]
                if key in motion['flags']:
                    tags.append(f'<a class="bad" href="{url}{max(1,idx-2)}" target="_blank">{caption} {count} 步</a>')
            if tags:line+='<br>待复核　'+' · '.join(tags)
        elif state=='running'  and (name,seed)==(cur.get('task'),cur.get('seed')):
            line+='<td colspan="5">正在采集</td>'
            panel=f'第 {j["order"]} 局 · {names[name]} {seed} · 重置地图或核验中'
            if seed==now.get('seed') and name==now.get('task'):
                s=now
                bag='　'.join(k+' '+str(int(s['bag'][key])) for key,k in items.items())
                age=max(0,int(time.time()-(run/'now.json').stat().st_mtime))
                stale=f' · 最近画面距今 {age} 秒' if age>30 else ''
                panel=f"""<img width="320" height="320" src="{s['frame']}" alt="动作后画面"><div><h2>第 {j['order']} 局　{names[name]}　{seed}</h2>
                <b>{s['ticks']:,} 刻　{int(s['step']):,} 次决策　{int(s['seconds'])} 秒{stale}</b>
                <p>生命 {s['life']:g}　饥饿 {s['food']:g}　空气 {s['air']:g}</p>
                <p>{html.escape(s['phase'])} · {html.escape(s['action'])}　{html.escape(s['reason'])}</p><p>{bag}</p>
                <p>封顶 {'是' if s['sealed_after'] else '否'}　井内放置火把 {s['torch_sealed']} 次　坐标 {s['x']:.1f}, {s['y']:.1f}, {s['z']:.1f}</p></div>"""
        else:line+='<td colspan="5">待采集</td>'
        table.append(line+'</tr>')
    label={'running':'运行中','finished':'结束','interrupted':'中断，请查看 run.log','paused':'已暂停'}[state]
    refresh='<meta http-equiv="refresh" content="5">' if state=='running' else ''
    version=REFERENCE[:12]
    title=f'{machine} 组 · 04 版 · 30 局 · {version}'
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">{refresh}<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
    <style>body{{max-width:1180px;margin:auto;padding:22px;background:#f4f5ee;color:#153d35;font:16px/1.6 "Microsoft YaHei",sans-serif}}h1,h2,p{{margin:6px 0}}small{{color:#526460}}main,section{{background:white;border:1px solid #dce1dc;border-radius:14px;padding:18px;margin:16px 0;overflow:auto}}main{{display:flex;gap:24px;align-items:center}}img{{image-rendering:pixelated;border-radius:8px}}table{{border-collapse:collapse;font-size:14px;width:100%}}td,th{{text-align:left;padding:8px;vertical-align:top;white-space:nowrap;border-bottom:1px solid #e3ebe5}}td:last-child{{white-space:normal;min-width:165px}}a{{display:inline-block;color:#196959;text-decoration:underline;text-underline-offset:3px}}.ok,.bad{{font-weight:bold}}.bad{{color:#a14616}}progress{{width:100%;accent-color:#247c5e}}@media(max-width:720px){{main{{flex-wrap:wrap}}img{{max-width:100%;height:auto}}}} </style>
    <small>路线三 / 128×128 / 33 个宏动作 / 重复 8　·　{time.strftime('%Y-%m-%d %H:%M:%S')}　·　{label}</small>
    <h1>{title}</h1><b>已核验 {n}/30　目标达标 {hits}　已完成 {steps:,} 步 / {ticks:,} 刻</b>
    <progress value="{n}" max="30"></progress><main>{panel or ('切换地图或复核回放中' if state=='running' else label)}</main>
    <small>运行时每 5 秒刷新。点击回放或里程碑跳转。计数包含失败轨迹，未筛选。已排除封顶等待。未封顶时连续原地蹲伏 ≥8 步、静止 ≥48 步或 3×3 格内停留 ≥96 步会标出复核入口。停留可能是挖矿等正常动作。</small>
    <section><table><tr><th>局</th><th>任务</th><th>种子</th><th>用途</th><th>完整回放</th><th>决策</th><th>刻</th><th>分数</th><th>里程碑</th></tr>{''.join(table)}</table></section></html>"""
    atomic(run/'PROGRESS.html',page)
    if target!=run:
        for name in ('jobs.json','progress.json','batch.state','version.json'):
            if (run/name).is_file():atomic(target/name,(run/name).read_text())
        atomic(target/'PROGRESS.html',page)

if __name__=='__main__':
    machine=sys.argv[1]
    assert machine in ('A','B','C')
    run=base/'results'/machine
    target=Path(os.environ.get('MC_TEAM_MIRROR',str(run))).resolve()
    while True:
        state=(run/'batch.state').read_text().strip()
        if state=='running' and not Path('/proc',sys.argv[2]).exists():state='interrupted'
        try:render(machine,run,target,state)
        except Exception:
            traceback.print_exc()
            if state!='running':raise
        if state!='running':break
        time.sleep(4)
