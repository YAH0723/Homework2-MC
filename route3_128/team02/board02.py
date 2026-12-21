"""Team02 local progress page; read-only outside PROGRESS.html."""
import os,sys,time,html,traceback
from pathlib import Path
from board01 import read,items
from upgrade03 import OLD
from liveutil import atomic
import csv
def render(m,run,phase):
    with open(m+'.csv',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    done=read(run/'progress.json') or []
    stats={j['seed']:j for j in done}
    cur=read(run/'status.json').get('job',{})
    now=read(run/'now.json')
    banner=''
    table=[]
    for j in rows:
        seed=int(j['seed'])
        sub='demo/'+j['task']+'-'+str(seed)
        info=stats.get(seed)
        line=f"<tr><td>{j['order']}</td><td>{seed}</td><td>{j['first_cn']} → {j['second_cn']}</td>"
        if info:
            mark='达标' if info['valid'] else '未达标'
            if info['teacher_snapshot']==OLD:mark+=' · 03 留用'
            label={'natural_validation':'自然验证','natural_fallback':'自然回退','shifted':'改点实验'}[info['spawn']]
            line+=f"""<td><a href="{sub}/spawn.json">{label}</a> {info.get('distance') or '—'}</td>
<td>{info['steps']} / {info['ticks']}</td><td><a href="{sub}/REVIEW.html">{mark} · 回放</a>　"""
            for name,step in info['marks']:line+=f'<a href="{sub}/REVIEW.html#step={step}">{html.escape(name)}</a> '
            line+='</td>'
        elif cur.get('seed')==seed and phase=='running':
            line+='<td colspan=3>开局检查 / 采集中 / 核验中</td>'
            banner=f"<h2>当前第 {j['order']} 局　{j['second_cn']}　{seed}</h2>"
            if now.get('seed')==seed and now.get('task')==j['task']:
                bag='　'.join(k+' '+str(int(now['bag'][key])) for key,k in items.items())
                banner+=f"""<img width=320 height=320 src="{now['frame']}" alt="实时画面">
<p>{now['ticks']} 刻　{now['step']} 步　{html.escape(now['phase'])}　{html.escape(now['action'])}　生命 {now['life']}　饥饿 {now['food']}　空气 {now['air']}</p><p>{bag}</p>"""
        else:line+='<td colspan=3>待采集</td>'
        table.append(line+'</tr>')
    refresh='<meta http-equiv=refresh content=5>' if phase=='running' else ''
    atomic(run/'PROGRESS.html',f"""<!doctype html><html lang=zh-CN><meta charset=utf-8>{refresh}<title>第二批 · {m}</title>
<style>body{{max-width:1100px;margin:auto;padding:20px;font:16px/1.65 sans-serif;background:#f5f6ed;color:#183634}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}a{{color:#076751}}img{{image-rendering:pixelated}}progress{{width:100%}}</style>
<h1>第二批 · {m}组　{phase}</h1>核验 {len(done)} / 30　达标 {sum(j['valid'] for j in done)}　改点 {sum(j['spawn']=='shifted' for j in done)}　自然回退 {sum(j['spawn']=='natural_fallback' for j in done)}　自然验证 {sum(j['spawn']=='natural_validation' for j in done)}
<progress value={len(done)} max=30></progress>{banner}
<p>距离按本次探测的自然出生位置计算。改点示范单列，尚未纳入训练。任务未达标的原片仍须交回。</p>
<table><tr><th>序号</th><th>种子</th><th>第一批 → 第二批</th><th>开局 / 距离（格）</th><th>决策 / 刻</th><th>回放与里程碑</th></tr>{''.join(table)}</table></html>""")
if __name__=='__main__':
    m,pid=sys.argv[1:]
    run=Path('results')/m
    while True:
        phase=(run/'batch.state').read_text().strip()
        if phase=='running' and not Path('/proc',pid).exists():phase='interrupted'
        try:render(m,run,phase)
        except Exception:
            traceback.print_exc()
            if phase!='running':raise
        if phase!='running':break
        time.sleep(5)
