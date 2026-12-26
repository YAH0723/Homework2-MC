import json,subprocess,sys,time,os
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
import shutil
ff=shutil.which('ffmpeg')
if not ff:
    import imageio_ffmpeg
    ff=imageio_ffmpeg.get_ffmpeg_exe()
jobs=json.loads((root/'seeds.json').read_text())
assert len(jobs)==len(set(j['seed'] for j in jobs))==10
jobs=[j for j in jobs if j['id'].startswith('R09-')]
assert len(jobs)==1
def chapters(j):
    f=root/j['id']/'steps.jsonl'
    tags={};previous={};recent=[]
    for line in f.read_text().splitlines():
        r=json.loads(line)
        def event(k,b):
            if b:tags.setdefault(k,r['start'])
        recent=(recent+[r['macro']])[-6:]
        if len(recent)==6 and recent[0].startswith('turn_') and recent[0]!=recent[1] and recent==recent[:2]*3:
            event('来回转向',True)
        event('比较地形',r['reason']=='land_scan')
        event('发现树冠',r['tree'] and r['tree'][0]=='crown')
        event('按记忆找树',r['reason'] in ('remember_tree','remember_turn'))
        event('调整站位',r['reason']=='tree_reposition')
        event('识别树干',r['tree'] and r['tree'][0]=='trunk')
        event('尝试砍树',r['reason']=='cut_tree')
        event('寻找掉落物',r['reason'].startswith('collect_'))
        event('捡到原木',r['log'])
        event('集齐三块',r['log']>=3)
        event('合成工作台',r['crafting_table'])
        event('制剑',r['wooden_sword'])
        event('制镐',r['wooden_pickaxe'])
        event('按记忆找动物',r['reason']=='remember_animal')
        event('疑似煤矿',r['coal_view'])
        event('按记忆找煤',r['reason']=='remember_coal')
        event('找矿',r['skill']=='torch')
        event('搜索动物',r['reason']=='hunt_scan')
        event('切剑',r['reason']=='draw_sword')
        event('追击',r['reason']=='pursue')
        event('挥剑',r['macro']=='attack' and r['chase'])
        event('再次挥剑',r['macro']=='attack' and r['swings']>=2)
        event('追踪丢失',r['transition']=='lost')
        event('拾肉',r['meat'])
        event('恢复找矿',previous.get('chase') and r['skill']=='torch')
        event('圆石',r['cobblestone'] and r['skill']=='torch')
        event('煤',r['coal'])
        event('火把',r['torch'])
        event('避仙人掌',r['reason'].startswith('cactus'))
        event('避洞口',r['reason'].startswith('edge'))
        event('上浮',r['reason']=='surface')
        event('下挖',r['macro']=='dig_down')
        event('封顶',r['sealed'])
        event('庇护确认',r['roof_verified'])
        previous=r
    return tags
def timeline(j):
    result=[]
    for line in (root/j['id']/'steps.jsonl').read_text().splitlines():
        r=json.loads(line)
        mem={k:[v['x'],v['z'],round((r['start']-v['t'])/20,1)] for k,v in r['targets'].items()}
        result.append([r['start'],r['macro'],r['reason'],r['tree'],mem,r['skill'],int(r['log']),int(r['meat']),int(r['coal']),int(r['torch']),round(r['life'],1)])
    return result
def write_page():
    done=[dict(j,events=chapters(j),trace=timeline(j)) for j in jobs if (root/(j['id']+'.mp4')).exists()]
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7 · R09 复测</title>
<style>*{box-sizing:border-box}body{max-width:1020px;margin:3vh auto;padding:12px 20px;font:16px/1.55 system-ui,'Microsoft YaHei';background:#101a1a;color:#ecf2eb}small{color:#91c6ad;letter-spacing:.08em}h1{margin:4px 0 20px;font-size:28px}main{display:grid;grid-template-columns:minmax(0,2.15fr) minmax(220px,1fr);gap:20px}video{width:100%;max-height:75vh;background:black;border-radius:8px;aspect-ratio:1}a{color:#b8eac7}button{width:100%;font:inherit;text-align:left;padding:9px 12px;background:#1d2d2c;border:0;border-radius:6px;color:#e8f2ed;margin:0 0 7px;cursor:pointer;font-variant-numeric:tabular-nums}button.active,button:hover{background:#a9e5bc;color:#142421}footer{margin-top:10px;display:flex;flex-wrap:wrap;gap:16px}#info{margin:0 0 10px}@media(max-width:650px){main{display:block}nav{margin-top:20px}}</style>
<small>V7 · DAPG06　/　4 倍速　/　无声</small><h1>R09　动物识别与连续追猎</h1>
<main><section><video controls playsinline preload="metadata"></video><footer><a id="mp4">打开 MP4</a><a id="raw">逐步回放</a><a id="old">DAPG05b 旧版</a></footer><p id="events"></p><small>章节会提前 2 秒播放。避险标签表示触发动作，不代表成功脱险。</small></section><nav><div id="info">选择种子</div></nav></main>
<style>aside{background:#182727;padding:14px;border-radius:7px;font-variant-numeric:tabular-nums}aside p{margin:4px 0 14px}#events{display:flex;flex-wrap:wrap}#events button{margin-bottom:6px}#state{white-space:pre-line}#events button:focus-visible{outline:2px solid white}aside strong{color:#b8eac7}</style>
<script>const jobs=JOBS, v=document.querySelector('video'),nav=document.querySelector('nav');let at=0;
const buttons=jobs.map((j,i)=>{const b=document.createElement('button');b.textContent=j.id.slice(1,3)+'　'+j.seed;b.onclick=()=>select(i,true);nav.appendChild(b);return b});
function select(i,play){at=i;const id=jobs[i].id;v.src=id+'.mp4';document.querySelector('#mp4').href=v.src;document.querySelector('#raw').href=id+'/replay.html';document.querySelector('#old').href='../reference/DAPG05b-R09.mp4';buttons.forEach((b,k)=>b.classList.toggle('active',i===k));const box=document.querySelector('#events');box.replaceChildren();for(const [key,t] of Object.entries(jobs[i].events)){const b=document.createElement('button');b.style='width:auto;margin-right:6px;padding:4px 8px;font-size:14px';b.textContent=key+' '+String(Math.floor(t/4800)).padStart(2,'0')+':'+String(Math.floor(t/80)%60).padStart(2,'0');b.onclick=()=>{v.currentTime=Math.max(0,t/80-2);v.play().catch(()=>{})};box.appendChild(b)}if(play)v.play().catch(()=>{})}

if(jobs.length)select(Math.max(0,jobs.findIndex(j=>j.id.startsWith(location.hash.slice(1)))),false);else setTimeout(()=>location.reload(),30000)</script></html>"""
    if done:
        script=(root/'panel.js').read_text(encoding='utf8')
        html=html.replace('</html>','<script>'+script+'</script></html>')
    tmp=root/'index.part'
    tmp.write_text(html.replace('COUNT',str(len(done))).replace('JOBS',json.dumps(done)),encoding='utf8')
    os.replace(tmp,root/'index.html')
    return len(done)
def encode(j):
    uid=j['id'];out=root/(uid+'.mp4')
    p=root/uid
    with np.load(p/'replays/student.npz') as f:
        meta=json.loads(str(f['meta']));frames=f['frames']
    assert meta['seed']==j['seed'] and len(frames)==len(meta['trace'])
    t=np.array([r['ticks'] for r in meta['trace']])
    assert t[0]==0 and np.all(np.diff(t)>0)
    # 20 ticks per second, 4x playback at 10 fps = 8 game ticks per video frame.
    idx=np.searchsorted(t,np.arange(0,t[-1],8),side='right')-1
    idx[-1]=len(t)-1
    tmp=out.with_suffix('.part.mp4')
    cmd=[str(ff),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','128x128','-r','10','-i','pipe:0','-an','-vf','scale=512:512:flags=neighbor','-c:v','libx264','-threads','2','-crf','16','-preset','veryfast','-pix_fmt','yuv420p','-g','30','-movflags','+faststart',str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in idx:proc.stdin.write(frames[i].tobytes())
        proc.stdin.close()
        assert proc.wait()==0
    check=subprocess.check_output([str(ff),'-v','error','-xerror','-threads','2','-i',str(tmp),'-progress','pipe:1','-f','null','-'],text=True)
    assert int([s.split('=')[1] for s in check.splitlines() if s.startswith('frame=')][-1])==len(idx)
    os.replace(tmp,out)
    print('verified',uid,flush=True)
if __name__=='__main__':
    while write_page()<1:
        for j in jobs:
            if (root/j['id']/'result.json').is_file() and not (root/(j['id']+'.mp4')).exists():
                encode(j);write_page()
        if '--once' in sys.argv:break
        time.sleep(10)
