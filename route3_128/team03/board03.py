"""Local live dashboard, optionally mirror only verified replays to a second drive."""
import csv
import html
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from board01 import read, digest, names, items
from runner.liveutil import atomic

ROOT=Path(__file__).resolve().parent
STATES=dict(running='采集中',checking='逐局复核中',paused='已暂停',finished='全组核验完成',
            pilot_done='首四局已结束',interrupted='技术中断，请检查 run.log')


def group_id(group):
    # The single-group and all-group ZIPs have the same identity for the same queue.
    # Everything else, including cross-group constraints, is verified separately.
    import hashlib
    files = (group+'.csv', 'QUOTAS.csv','queue03.py','board03.py','batch03.sh','ref.sha256')
    return hashlib.sha256(''.join(digest(ROOT/n) for n in files).encode('ascii')).hexdigest()


def mirror(p,out):
    if p==out or (out/'REVIEW.html').is_file():return
    out.mkdir(parents=True,exist_ok=True)
    for name in ['checked.json','motion.json','summary.json','REVIEW.html']:
        tmp=out/('.'+name+'.part')
        shutil.copyfile(p/name,tmp)
        if digest(tmp)!=digest(p/name):raise IOError(name)
        os.replace(tmp,out/name)


def render(group,run,target,state):
    target.mkdir(parents=True,exist_ok=True)
    with (ROOT/(group+'.csv')).open(encoding='utf-8-sig') as fp:
        jobs=list(csv.DictReader(fp))
    plan=group_id(group)
    live=read(run/'now.json')
    cur=read(run/'status.json').get('job',{})
    done=hits=steps=ticks=0
    rows=[]
    panel=''
    for j in jobs:
        task=j['task']
        seed=int(j['seed'])
        rel=Path('demo')/f'{task}-{seed}'
        p=run/rel
        first='验证' if j['split']=='val' else '训练候选'
        if int(j['attempt']):first+=' · 补选'
        start=f"""<tr><td>{j['order']}</td><th>{names[task]}</th><td>{seed}</td><td>{first}</td>"""
        if (p/'ready.json').is_file():
            s=read(p/'summary.json')
            a=read(p/'checked.json')
            assert a['verified'] and s['snapshot']==plan and (s['task'],s['seed'],s['machine'])==(task,seed,group)
            if target!=run:mirror(p,target/rel)
            done+=1
            hits+=int(a['valid'])
            steps+=s['steps']
            ticks+=s['ticks']
            url=rel.as_posix()+'/REVIEW.html#step='
            label='达标' if a['valid'] else ('死亡' if a['died'] else '未达标')
            links='　'.join(f'<a target="_blank" href="{url}{i}">{html.escape(k)}</a>' for k,i in a['marks'])
            motion=read(p/'motion.json')
            for k in motion['flags']:
                size,i=motion['best'][k]
                name={'hold':'连蹲','still':'静止','local':'局部停留'}[k]
                links+=f'　<a class="warn" target="_blank" href="{url}{i}">{name} {size} 步</a>'
            line=f"""<td><a class="{'ok' if a['valid'] else 'warn'}" target="_blank" href="{url}1">{label} · 回放</a></td><td>{s['steps']}</td><td>{s['ticks']}</td><td>{s['episode']['score']:g}</td><td>{links}</td>"""
        elif state=='running' and (task,seed)==(cur.get('task'),cur.get('seed')):
            line='<td colspan="5">正在采集</td>'
            panel=f"""<div><h2>第 {j['order']} 局 · {names[task]} · {seed}</h2>"""
            if live.get('seed')==seed and live.get('task')==task:
                bag='　'.join(f"{title} {int(live['bag'][key])}" for key,title in items.items())
                age=int(time.time()-(run/'now.json').stat().st_mtime)
                panel=f"""<img width="320" height="320" alt="最近画面" src="{live['frame']}">"""+panel
                panel+=f"""<b>{live['ticks']} 游戏刻 · {live['step']} 次决策 · {int(live['seconds'])} 秒</b>
                <p>生命 {live['life']:g}　饥饿 {live['food']:g}　空气 {live['air']:g}　手持 {html.escape(str(live['hand']))}</p>
                <p>{html.escape(live['phase'])}　{html.escape(live['action'])}　{html.escape(live['reason'])}</p>
                <p>{bag}</p><p>封顶 {'是' if live['sealed_after'] else '否'}　井内放火把 {live['torch_sealed']} 次　坐标 {live['x']:.1f}, {live['y']:.1f}, {live['z']:.1f}　画面距今 {age} 秒</p>"""
            else:panel+='正在重置地图'
            panel+='</div>'
        else:
            line='<td colspan="5">待采集</td>'
        rows.append(start+line+'</tr>')
    refresh='<meta http-equiv="refresh" content="5">' if state in ('running','checking') else ''
    title=f'第三批 · {group} 组 · {STATES[state]}'
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">{refresh}<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
    <style>body{{max-width:1160px;margin:auto;padding:22px;background:#f3f6f1;color:#173b33;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}}h1,h2,p{{margin:7px 0}}main,section{{background:white;border-radius:14px;padding:15px;margin:14px 0;overflow:auto}}main{{display:flex;flex-wrap:wrap;gap:20px;align-items:center}}main div{{flex:1;min-width:220px}}img{{image-rendering:pixelated;max-width:100%;height:auto}}progress{{width:100%;accent-color:#14715c;height:20px}}table{{border-collapse:collapse;font-size:14px;width:100%}}td,th{{white-space:nowrap;border-bottom:1px solid #dfe7de;text-align:left;padding:8px}}td:last-child{{white-space:normal;min-width:230px}}a{{color:#076b54;text-underline-offset:3px}}.warn{{color:#a1461d}}thead{{background:#eff5ef}}</style>
    <small>教师 04 · 自然出生 · 128 × 128 · 33 动作 · 重复 8 · 清单 {plan[:12]}　{time.strftime('%F %T')}</small>
    <h1>{title}</h1><b>已核验 {done}/100　任务达标 {hits}　原始决策 {steps:,}　累计 {ticks:,} 刻</b>
    <progress max="100" value="{done}"></progress><main>{panel or ('切换地图或生成回放中' if state=='running' else STATES[state])}</main>
    <small>运行期间每 5 秒刷新。点击回放或里程碑可定位对应步骤。连蹲、静止、局部停留仅提示复核。未达标原片也保留。</small>
    <section><table><thead><tr><th>局</th><th>任务</th><th>种子</th><th>用途</th><th>回放</th><th>步数</th><th>游戏刻</th><th>分数</th><th>里程碑及复核标记</th></tr></thead><tbody>{''.join(rows)}</tbody></table></section></html>"""
    atomic(run/'PROGRESS.html',page)
    if target!=run:
        for filename in ['jobs.json','progress.json','version.json','batch.state']:
            if (run/filename).is_file():atomic(target/filename,(run/filename).read_text())
        atomic(target/'PROGRESS.html',page)


if __name__=='__main__':
    group,pid=sys.argv[1:]
    run=ROOT/'results'/group
    target=Path(os.environ.get('TEAM03_MIRROR',str(run))).resolve()
    while True:
        state=(run/'batch.state').read_text().strip()
        if state in ('running','checking') and not Path('/proc',pid).exists():state='interrupted'
        try:render(group,run,target,state)
        except Exception:
            traceback.print_exc()
            if state not in ('running','checking'):raise
        if state not in ('running','checking'):break
        time.sleep(4)
