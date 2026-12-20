"""Build a self-contained audit page. Input is one complete raw episode."""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from mc_rl.features import MEAT_ITEMS, VECTOR_INVENTORY_ITEMS, VECTOR_NAMES, task_of_vectors
from mc_rl.macros import MACROS, MACRO_DESCRIPTIONS
from mc_rl.tasks import get_task, TASK_INDEX
from mc_rl.render import _png

ITEMS = dict(log='原木', planks='木板', stick='木棍', crafting_table='工作台',
             wooden_sword='木剑', wooden_pickaxe='木镐', meat='肉', dirt='泥土',
             cobblestone='圆石', coal='煤', torch='火把', furnace='熔炉')
PRODUCTS = {'craft_planks':'planks', 'craft_stick':'stick','craft_table':'crafting_table',
            'craft_pickaxe':'wooden_pickaxe', 'craft_sword':'wooden_sword', 'craft_torch':'torch'}
PLACES = {'place_table':'crafting_table','place_torch':'torch'}
MOVES = {'forward','forward_jump','sprint_jump','back'}


def number(x):
    v = round(x, 4)
    return int(v) if v == int(v) else v


def compile_episode(folder):
    summary = json.loads((folder/'summary.json').read_text())
    episode = summary['episode']
    task = get_task(summary['task'])
    with np.load(folder/'replays/teacher.npz', allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
        frames = z['frames']
    trace = meta['trace']
    decisions = [json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines() if s.strip()]
    n = len(decisions)
    assert n and n == len(trace)-1 == len(frames)-1 == summary['steps']
    assert frames.dtype == np.uint8 and frames.shape[1] == frames.shape[2]
    with np.load(folder/'demo.npz', allow_pickle=False) as x:
        vec, masks, labels = x['vec'], x['mask'], x['labels']
        assert vec.shape==(n,67) and masks.shape==(n,33) and labels.shape==(n,)
        assert (x['groups']==summary['seed']).all()
        assert np.array_equal(x['pov'],frames[:-1])
        assert (task_of_vectors(vec)==TASK_INDEX[task.name]).all()
        assert ((0<=labels)&(labels<len(MACROS))).all()
        assert masks[np.arange(n),labels].all()
    # Keep the final observation separate. The training vectors stop one frame earlier.
    for i, state in enumerate(trace):
        if i<n:
            state['air']=round(float(vec[i,3])*300)
            for k in ('cobblestone','furnace'):
                j=len(VECTOR_NAMES)+2+VECTOR_INVENTORY_ITEMS.index(k)
                state[k]=round(math.expm1(3*float(vec[i,j])))
        for k in list(state):
            if isinstance(state[k],float):
                state[k]=number(state[k])
    points={}
    issues=[]
    repeats=[]
    pauses=[]
    start=0
    still=0
    for step,(d,a,b) in enumerate(zip(decisions,trace,trace[1:]),1):
        op=b['macro']
        assert step==d['step'] and d['action']==op==MACROS[labels[step-1]]
        assert b['ticks']>=a['ticks']
        b['phase']=d.get('phase','')
        # Diagnostic metadata belongs to this step, never to BC inputs.
        for k in ('attack_hand','bri','tunnel'):
            if d.get(k) is not None:
                b[k]=d[k]
        aimed=(d.get('pre_ray') or {}).get('type')
        if aimed:
            b['aimed']=aimed
        feedback=d.get('progress') or {}
        detail=''
        if feedback.get('trigger'):detail='接近反复失败，暂时绕开同侧树冠入口'
        elif feedback.get('leaving'):detail='优先走离失败入口'
        elif feedback.get('block_removed'):detail='复查上一击，目标格已空'
        elif feedback.get('stride')=='blocked':detail='上一步移动不足 0.15 格'
        details=[detail,d.get('plan',''),d.get('reason',''),d.get('water_event',''),d.get('loop_event',''),d.get('shore_event',''),d.get('hunt_event','')]
        stride=d.get('goal_stride') or {}
        for k,label in [('junction','记忆路口'),('return_to','回退至'),('new_branch','新出口'),('branch_done','通过岔路'),('table_site','放台候选'),('stable_site','已确认落地')]:
            if stride.get(k) is not None:details.append(label+' '+str([round(v,2) for v in stride[k]]))
        for k,label in [('cactus','避让仙人掌'),('meat_credit','完成目标'),('site_reject','放弃坑位'),('site_candidate','换到'),('switch_to_shelter','转入庇护'),('exposed_ore','露天煤矿'),('frontier_yaw','搜索新方向'),('ore_timeout','暂避不可达矿点')]:
            if k in stride:details.append(label+' '+str(stride[k]))
        guard=d.get('defense') or {}
        if guard.get('possible_fall'):details.append('落地后延迟扣血，保留当前任务')
        if d.get('action') in ('place_torch','craft_torch','seal_above') or d.get('torch_sealed'):
            details.append('井内放置 %d · 亮度读数 %g → %g'%(d['torch_sealed'],d['light_before'],d['light_after']))
        if guard.get('enemy'):
            details.append(str(guard['enemy'])+' #'+str(guard['id'])+' 水平 '+str(guard['distance'])+' 格')
        if guard.get('alarm'):details.append(guard['alarm'])
        if guard.get('loss'):details.append('上一步掉血 '+str(guard['loss']))
        if d.get('goal_stride',{}).get('waypoint'):
            details.append('出口路径下一格 '+str(d['goal_stride']['waypoint']))
        if d.get('trail_exit'):details.append(d['trail_exit'])
        if d.get('tree_lock'):
            lock=d['tree_lock']
            details.append(('树干' if lock[0]=='log' else '树冠')+' '+str(tuple(lock[1:])))
        note=d.get('tree_event',{})
        if note.get('crown_result'):details.append(note['crown_result'])
        if 'crown' in note:
            details.append('树冠区域 '+str(tuple(note['crown']))+' · 试清 '+str(note['openings'])+' 次')
        if d.get('cut_cell'):details.append('清障目标 '+str(tuple(d['cut_cell'])))
        if d.get('prey'):
            details.append(d['prey'][0]+(' #'+str(d['prey_id']) if d.get('prey_id') else ''))
        if b['meat']>a['meat']:details.append('背包确认获得肉类')
        b['why']=' · '.join(dict.fromkeys(str(part) for part in details if part))
        b['legal']=[int(k) for k in np.flatnonzero(masks[step-1])]
        b['dist']=round(math.hypot(b['x']-a['x'], b['z']-a['z']),3)
        def gain(k):return k in a and k in b and b[k]>a[k]
        def used(k):return k in a and k in b and b[k]<a[k]
        def first(k):points.setdefault(k,step)
        for key in ('log','planks','stick','crafting_table','wooden_sword','wooden_pickaxe','meat','cobblestone','coal','torch'):
            if gain(key):first('获得'+ITEMS[key])
        warn=None
        if op=='equip_pickaxe':
            stow=a['hand']=='wooden_pickaxe'
            if b['hand']==('air' if stow else 'wooden_pickaxe'):
                first('收镐空手' if stow else '装备木镐')
            else:
                warn='未确认切回空手' if stow else '未确认装备木镐'
        if aimed=='stone':
            first('准星出现石块')
        if b['phase'] in ('对准裸石','靠近裸石'):
            first('接近零散裸石')
        if op=='chop' and b['phase']=='零散试挖':
            first('首次零散试挖')
        if b.get('tunnel'):
            first('锁定石壁')
        if op=='chop' and aimed=='stone' and (b.get('tunnel') or b['phase']=='试挖石壁'):
            first('首次开挖')
        if b['phase']=='退出石壁' or (b.get('tunnel') or {}).get('stage')=='exit':
            first('开始退出石壁')
        if op=='chop' and aimed=='coal_ore':
            first('挥镐采煤' if b.get('attack_hand')=='wooden_pickaxe' else '向煤矿挥击')
        if op in PLACES:
            if used(PLACES[op]):first('放下'+ITEMS[PLACES[op]])
            else:warn='放置当步库存未减少'
        if op in PRODUCTS and not gain(PRODUCTS[op]):warn='合成当步没有新增'+ITEMS[PRODUCTS[op]]
        if op=='equip_meat' and b['hand'] in MEAT_ITEMS:first('手持肉')
        if b['food']<20:first('饥饿值出现缺口')
        if d.get('phase')=='上浮换气':first('换气保护')
        if a['air']<300 and b['air']>=300:first('恢复满空气')
        if d.get('phase')=='主动涉水':first('主动涉水尝试')
        if d.get('shore_event','').startswith('已向内陆'):first('确认离岸')
        if d.get('loop_event'):first('首次循环处置')
        if a['meat'] and op=='sprint_jump':first('获肉后跑跳')
        if op=='eat':
            if used('meat') and gain('food'):first('实际进食')
            else:warn='当步未确认进食'
        if op=='dig_down':first('开始下挖')
        if op=='seal_above':
            first('尝试封顶')
            if not used('dirt') and not used('cobblestone'):warn='未见封顶材料减少' if 'cobblestone' in b else None
        if set(b.get('newly',[])) & {'shelter','sealed'}:first('封顶达标')
        if b['life']<a['life']:first('首次掉血')
        if op in MOVES and b['dist']<.15:
            still+=1
            if still==2:pauses.append([step-1,'连续移动但水平位移小'])
        else:still=0
        if warn:
            b['warn']=warn
            if step==1 or trace[step-1].get('warn')!=warn:issues.append([step,warn])
        if step==1 or op!=a['macro']:start=step
        if (step==n or op!=trace[step+1]['macro']) and step-start+1>=5:
            length=step-start+1
            repeats.append([start,op,length])
            for i in range(start,step+1):trace[i]['run']=[i-start+1,length]
    if not episode.get('success'):issues.append([n,'本局结束时未达标'])
    if episode.get('died'):issues.append([n,'本局死亡'])
    labels={m.key:m.text for m in task.milestones}
    labels.update({'★'+m.key:m.text for m in task.achievements})
    title=task.title+' · '+str(summary['seed'])
    return dict(title=title,task=task.name,goal=task.goal,seed=summary['seed'],status=summary['status'],
                success=episode.get('success',False),ticks=trace[-1]['ticks'],score=episode.get('score'),
                items=ITEMS,trace=trace,steps=n,size=int(frames.shape[1]),macros=MACROS,
                descriptions=MACRO_DESCRIPTIONS,points=points,issues=sorted(issues+pauses),
                labels=labels,repeats=repeats),frames


def build(folder):
    folder=Path(folder)
    data,frames=compile_episode(folder)
    template=Path(__file__).with_name('viewer_template.html').read_text()
    pre,post=template.split('@@FRAMES@@')
    images={}
    refs=[]
    dst=folder/'REVIEW.html'
    tmp=folder/'.REVIEW.part'
    with tmp.open('w',encoding='utf-8') as out:
        out.write(pre.replace('@@TITLE@@',data['title']))
        for frame in frames:
            key=hashlib.sha256(frame.tobytes()).digest()
            if key not in images:
                if images:out.write(',')
                images[key]=len(images)
                out.write('"'+base64.b64encode(_png(frame)).decode('ascii')+'"')
            refs.append(images[key])
        data['refs']=refs
        out.write(post.replace('@@DATA@@',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')))
    tmp.replace(dst)
    print(dst,data['steps'],data['size'],len(images),'unique PNGs',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    build(parser.parse_args().folder)
