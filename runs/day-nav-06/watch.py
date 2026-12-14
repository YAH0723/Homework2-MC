from pathlib import Path
import io,base64,shutil,time,json,datetime
from PIL import Image
import numpy as np

runs=Path(__file__).resolve().parent.parent
out=Path('/mnt/e/Homework2-MC/runs/day-nav-progress')
out.mkdir(exist_ok=True)
cache={}
def data(folder):
    f=folder/'trace.jsonl'
    stamp=f.stat().st_size if f.exists() else 0
    if folder not in cache or cache[folder][0]!=stamp:
        r=[json.loads(l) for l in f.open() if l.endswith('\n')] if stamp else []
        cache[folder]=stamp,r
    return cache[folder][1]
def render():
    rows=[];latest=None
    for version in ('06',):
        d=runs/f'day-nav-{version}'
        for i,j in enumerate(json.loads((d/'jobs.json').read_text())):
            name='实跑版'
            seed=j['seed'];p=d/'run'/f'{i:03d}-survive_day-{seed}'
            status='等待';r=data(p)
            if not r:
                if p.exists():status='重置中'
                rows.append(f'<tr><td>{name}</td><td>{seed}</td><td>{status}</td><td colspan="7">—</td></tr>')
                continue
            latest=(r,p,name,seed);s=r[-1]['after']
            complete=(p/'result.json').exists()
            status='进行中'
            if complete:
                status='全天' if s['alive'] and s['ticks']>=23800 else ('死亡' if not s['alive'] else '已结束')
                fn=f'{version}-{seed}.html'
                if not (out/fn).exists():
                    shutil.copyfile(p/'replays/teacher.html',out/(fn+'.tmp'))
                    (out/(fn+'.tmp')).replace(out/fn)
                status=f'<a href="{fn}" target="_blank">{status} ↗</a>'
            a=[x['executed'] for x in r if not x['after']['sealed'] and x['before']['ticks']<10800]
            u=sum(m.startswith('turn_') for m in a)
            w=sum(m.startswith('walk_turn_') for m in a)
            wood=sum(max(0,x['after']['log']-x['before']['log']) for x in r)
            cells=[name,seed,status,int(s['ticks']),len(r),f'{100*u/max(1,len(a)):.1f}%',w,int(wood),int(s['life']), '是' if s['sealed'] else '否']
            rows.append('<tr>'+''.join(f'<td>{x}</td>' for x in cells)+'</tr>')
    if latest is None:return False
    r,p,name,seed=latest
    step=r[-1];s=step['before']
    with np.load(p/'raw'/f"{step['row']:06d}.npz") as f:
        b=io.BytesIO()
        Image.fromarray(f['pov']).save(b,format='PNG')
        photo=base64.b64encode(b.getvalue()).decode()
    done=(runs/'day-nav-06/end.txt').exists() or any((runs/f'day-nav-{n}/run/interrupted.json').exists() for n in ('06','07'))
    h="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">"""+('' if done else '<meta http-equiv="refresh" content="20">')+"""<title>全天实测进度</title><style>
body{font:16px/1.6 system-ui,"Microsoft YaHei";max-width:960px;background:#121c23;color:#e6efef;margin:4vh auto;padding:20px}
h1{font-size:26px}small,p{color:#a7babc}table{min-width:740px;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:9px 8px;border-bottom:1px solid #30434b}th{color:#adc0c3;font-weight:500}a,b{color:#70e7bf}.card{display:flex;gap:22px;flex-wrap:wrap;background:#1c2c35;border-radius:12px;padding:18px}img{image-rendering:pixelated;width:256px;height:256px}section{overflow:auto}h2{font-size:19px}</style>"""
    t=datetime.datetime.now().strftime('%m-%d %H:%M:%S')
    h+=f"""<h1>全天教师　走位与转向</h1><p>{t} 更新 · {'已停止刷新' if done else '约每 20 秒刷新'} · 单环境开发测试</p><div class="card"><img alt="最近记录的动作前画面" src="data:image/png;base64,{photo}"><div><h2>{name}　地图 {seed}</h2><b>最近记录的动作前画面</b>　{s['ticks']:.0f} 刻<p>动作　{step['executed']}　·　{step['audit']['day_reason']}<br>生命 {s['life']:.0f}　饥饿 {s['food']:.0f}　光照 {s['light']:.0f}<br>位置　{', '.join(str(round(s[k],1)) for k in 'xyz')}<br>剩余原木 {s['log']:.0f}　肉 {s['meat']:.0f}　火把 {s['torch']:.0f}</p></div></div>
<h2>三张地图 · 点击已完成的状态查看回放</h2><section><table><tr><th>版本</th><th>地图</th><th>状态</th><th>游戏刻</th><th>决策</th><th>单独转向</th><th>边走边转</th><th>采木</th><th>生命</th><th>封顶</th></tr>{''.join(rows)}</table></section>
<p>表格统计到最新一次动作执行后。转向占比和边走边转的次数统计至封顶之前或前 10800 刻，取先到者。封顶后夜间画面可能全黑，观察游戏刻是否仍在增加。</p></html>"""
    (out/'index.tmp').write_text(h)
    (out/'index.tmp').replace(out/'index.html')
    return done
while not render():
    time.sleep(18)

