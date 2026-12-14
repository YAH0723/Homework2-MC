"""为单局全天教师回放生成同步文字说明，不调用环境。"""
from pathlib import Path
import json, math, hashlib

import sys
root=Path(sys.argv[1]).resolve()
folder, = (root/'run').glob('000-survive_day-*')
seed=int(json.loads((folder/'job.json').read_text())['seed'])
trace=(folder/'trace.jsonl').read_bytes()
assert hashlib.sha256(trace).hexdigest()==json.loads((folder/'result.json').read_text())['trace_sha']
rows=[json.loads(line) for line in trace.splitlines()]
assert rows
html=(root/'QUALITY.html').read_text()
data=json.loads(html.split("const data = ",1)[1].split(";\n",1)[0])
ep,=data["episodes"]
assert len(ep["rows"])==len(rows) and ep["seed"]==seed
for i,(view,r) in enumerate(zip(ep["rows"],rows)):
    assert r["row"]==i and view['action']==r["executed"] and view['nav']==r['audit']['navigation']
    for phase in ("before","after"):
        assert view[phase]==[r[phase].get(k) for k in data["state"]]

items=dict(log='原木',planks='木板',stick='木棍',crafting_table='工作台',wooden_pickaxe='木镐',wooden_sword='木剑',mutton='生羊肉',dirt='泥土',coal='煤炭',cobblestone='圆石',torch='火把',beef='生牛肉',porkchop='生猪肉',rabbit='生兔肉',chicken='生鸡肉')
verbs=dict(forward='向前走',forward_jump='向前跳',sneak='蹲下',turn_left_big='向左大转',turn_right_big='向右大转',turn_left='左转',turn_right='右转',walk_turn_left='边走边左转',walk_turn_right='边走边右转',look_up='抬头',look_down='低头',look_level='恢复平视',forward_left='斜向左前方走',forward_right='斜向右前方走',fine_right='向右微调',fine_down='向下微调',sprint_jump='冲刺跳',strafe_right='向右横移')
fixed=dict(craft_planks='把一根原木拆成四块木板，备好合成材料。', craft_stick='用两块木板做四根木棍，准备做工具柄。',craft_table='用四块木板合成一张工作台。',place_table='尝试把工作台放到身边，准备做工具。',craft_sword='做一把木剑，路上遇到动物时再使用。',craft_pickaxe='在工作台旁做木镐，准备采煤。',equip_sword='猎物已经进入准星，先拿出木剑。',attack='准星对着近处猎物，挥剑攻击。')
replan=dict(scan_horizon='走了一段路，顺便看看旁边有没有新的目标',inspect_ground='还没看清前面的落脚处，先确认地面',inspect_ceiling='准备跳台阶，先看头顶有没有挡住',aim_leaves='视野被近处的叶子夹住，先对准叶片',check_flank='直路受阻，先看看树干旁边还有没有路',lift_gaze='刚才镜头朝下，抬起来看远处',yaw_conflict='刚才连续左右来回转，先解除旧目标',no_progress='这条路线一直没有进展，先换个方向')
obstacles=dict(wall='直路被挡住',bypass='继续走刚才选的绕行路线',corner='前面有拐角',drop='前面有落差',unseen='落脚处还没看清',liquid='前方有水或其他液体')

replan.update(aim_trunk="准星碰到树叶，但树干有一部分露在外面，先瞄准那里",
              aim_animal="已经接近猎物，先瞄准再判断是否要绕路",
              clear_exit="尝试打开通路",blocked_edge="上次前进没有效果，换一条路",
              route_cycle="重复走到相同的位置，暂时换一条路",lost_lock="镜头反复转动，重新寻找目标")
verbs.update(back="后退",strafe_left="向左横移",jump="原地跳",fine_up="向上微调",fine_left="向左微调")
fixed.update(craft_torch="用煤和木棍做火把。",equip_pickaxe="准备用木镐开采。",eat="已有食物并且可以吃，尝试补充饥饿值。",
             equip_meat="拿出背包里的食物。",dig_down="准备庇护，尝试向下挖一层。",seal_above="抬头放置方块，尝试封住头顶的入口。",
             place_torch="尝试把火把放在庇护内。")
def goal(r):
    a=r['audit'];b=r["before"]
    if a["day_reason"]=="cross_water":return "选择过水路线"
    if a["day_reason"]=="water":return f"水域脱困 · 连续离水确认 {a['dry_steps']}/2"
    if 'coal_heading' in a['navigation']:
        return f"找煤 · 搜索时已记录 {a['navigation']['coal_areas']} 个区域"
    if a['day_reason']=='probe_stone':return "寻找煤矿 · 试挖石壁"
    if a['day_stage']=="wood":return f"采集原木 · 当前 {b['log']:g} 根"
    if a['day_stage']=="food":return f"途中狩猎 · 已有 {b['meat']:g} 块肉"
    return dict(coal="寻找煤矿",tools="制作工具与处理工作台",torch="准备火把",meal="准备进食",shelter="准备庇护",lighting="尝试照明",wait="留在庇护中",escape="脱险",daylight="白天巡视").get(a["day_stage"],"观察周围")

def why(r):
    i=r['row'];b=r['before'];a=r['audit'];n=a['navigation'];k=n.get('kind')
    act=r['executed'];v=verbs.get(act,act);rc=a["day_reason"];ray=(a["ray"] or {}).get("type")
    if not r["legal"]:return "教师提出的动作未通过动作掩码，环境实际执行了空动作。"
    if b["life"]<=0:return "生命已经归零。这是环境发出结束信号前最后几条记录。"
    if n.get("hunt_lost"):
        loss = n["hunt_lost"]
        cause = dict(scanned="已经扫视过最后目击点周围", lost_sight="长时间没有有效目击", no_progress="连续接近没有进展").get(loss["reason"],"这次追猎没有进展")
        return f"{cause}，距上次确认目标 {loss['age']:g} 刻。解除锁定，没有把这次追猎计作成功。"
    if n.get("replan")=="step_off_rim":
        return "脚下中心挖空，脚边仍有支撑。先对准可站立的一侧，检查整步落脚空间。"
    if n.get("bank_reselect"):
        return "原计划靠近已知水域，重新比较可走的陆地路线。"
    if n.get("unsafe_shaft"):
        cause = dict(displaced="离开了原先的井口范围",unexpected_drop="落差超出正常开挖深度",damage="在坑内受伤",
                     unstable="还没有站稳",left_shelter="站立位置发生变化",bad_floor="坑底不安全",unseen_floor="还看不清脚下",
                     unsafe_dig="不宜继续向下挖",unconfirmed_floor="无法确认准星正对脚下方块",side_open="侧面存在开口或无法确认实心墙",
                     unseen_walls="未看清全部侧墙",roof_open="上方有缺口",no_roof="未能确认封顶").get(n["unsafe_shaft"],"安全检查未通过")
        return cause+"，放弃当前庇护位置，寻找新址。"
    if n.get("roof_checked"):
        return "侧墙已检查，放置记录增加，实际观察到头顶的遮挡块。开始执行庇护内的安排。"
    if rc=="relocate_shaft":
        return (v or "调整位置")+"，离开未通过安全检查的位置，重新找落脚处。"
    if rc=="settle_shaft":return "刚刚下挖或尚未落稳，先暂停挖掘，等待高度稳定。"
    if rc=="short_dig":return "已对准脚下方块，短挖 8 刻后再判断高度与支撑。"
    if rc=="inspect_walls":
        return f"目前确认了 {len(n.get('shaft_walls',[]))}/8 个侧面。{v or '调整视角'}，检查脚边和头部高度的墙。"
    if rc=="seal_checked_shaft":
        return "四周脚边和头部高度的 8 个侧面均已确认。尝试在头顶放一块，下一步还要检查实际结果。"
    if rc=="inspect_shaft":return "检查坑底位置和需要使用的工具，再决定是否继续挖。"
    if b["sealed"] and rc=="continue_shaft" and act=="look_down":
        return "角色位置已经偏离原来的落脚点，教师仍在执行庇护动作，向下看。"
    if b["sealed"] and b["life"]<20 and act=="sneak":
        return "虽然已经受伤，教师仍把这里当作庇护处，继续蹲伏。"
    event=n.get("replan")
    if event=="cross_water":
        dest="朝选好的岸点前进" if n.get("goal") else "先沿看得见的水面探索"
        return "周围暂时没有步行出口，"+dest+"。"
    if rc=="water":
        desc=dict(reach_bank="按看过的地形接近岸点",surface="暂时看不到完整路线，沿原方向浮游",
            inspect_support="前跳受阻，低头看看这块岸壁下层能不能垫脚",
            inspect_bank="检查挖出台阶后能不能站直",aim_bank="调整准星，避免挖掉下面的支撑块",
            climb_step="上层已空出，尝试登上保留的台阶")
        if event in desc:return desc[event]+"。"
        if event=="cut_bank":
            if act=="equip_air":return "腾出手，准备挖掉岸壁上层。"
            if act=="equip_pickaxe":return "岸壁上层是石头，先换木镐。"
            return "只挖准星下的上层方块，留下垫脚的下层。"
    if rc in ("scan_last_sighting","reach_last_sighting","check_nearby") and n.get("age",0)>64:
        reason=dict(scan_last_sighting="在周围寻找",reach_last_sighting="回到上次目击点附近",check_nearby="换个位置再观察")[rc]
        return f"上次看见目标是 {n['age']:g} 刻前。{v or '调整位置'}，{reason}。"
    if rc=="check_nearby":return (v or "移动")+"，换个位置看猎物是否还在附近。"
    if rc=="reach_last_sighting":return (v or "移动")+"，靠近上次看见猎物的位置。"
    if rc=="scan_last_sighting":return (v or "查看")+"，在上次看到猎物的地方附近寻找。"
    if rc=="collect_meat":return "已看见掉落的肉，尝试接近拾取。"
    if rc=="pursue_prey" and act not in fixed:
        pet=dict(Cow="牛",Sheep="羊",Pig="猪",Chicken="鸡",Rabbit="兔子").get(n.get("entity"),"猎物")
        return "看到"+pet+"，"+(v or "调整位置")+"，尝试靠近或对准。"
    if b["crafting_table"]<r["after"]["crafting_table"] and act!="craft_table":
        return "尝试拆下工作台带走。看这次动作后的背包。"
    if n.get("hunt_collected") and rc=="scout_surface":
        meat=items.get(n["hunt_collected"],"肉")
        direction=n.get("coal_heading")
        aim=f"沿 {direction:.0f}° 方向" if direction is not None else ""
        return f"已确认{meat}入包，目前共有 {b['meat']:g} 块肉。恢复找煤，{aim}继续探索。"
    if rc=="scout_surface" and i and rows[i-1]["audit"]["day_stage"]=="food":
        h=n.get("coal_heading")
        target=f"按 {h:g}° 方向继续找煤" if h is not None else "继续找煤"
        return f"这次追逐结束。当前有 {b['meat']:g} 块肉，从这里{target}。"
    if rc in ("pursue_prey","collect_meat","daylight_food_opportunity") and i and rows[i-1]["audit"]["day_stage"]!="food":
        if k=="pickup":return "看见地上掉落的肉，尝试靠近拾取。"
        animal=dict(Cow="牛",Sheep="羊",Pig="猪",Rabbit="兔子",Chicken="鸡").get(n.get("entity") or ray,"动物")
        return "路上看到"+animal+"，暂时中断巡视。"+fixed.get(act,(v or "调整位置")+"，尝试接近或对准。")
    if n.get("coal_redirect")=="coal_loop":
        return "走了很远却没离开多远，或者又绕回了附近。放弃原落脚点，改往走得少的方向。"
    if n.get("coal_redirect")=="coal_blocked":
        return "一直没能走出原地，改个方向重新找路。"
    if n.get("replan")=="no_walkable_exit":
        return ("转入寻找庇护地点的阶段。" if rc=="find_dry_site" else "")+"没有选到可走的出口，"+(v or "转动视角")+"再看。这个判断只代表导航程序没找到路。"
    if n.get("replan")=="coal_reorient":return "转向新选的搜索方向，先看清前面的地形再移动。"
    if rc=="approach_stone":return "前面有一片石壁，还够不着，先沿能走的路靠近。"
    if rc=="water":
        if n.get('replan')=="scan_bank":return v+"，刚才在水里前进受阻，先环视四周找出口。"
        if n.get('replan')=="new_water_lane":return v+"，试试重新观察后选出的方向。"
        if act=="sneak":return "刚有一次看起来像上岸，先蹲下等下一次确认。"
        if act=="forward_jump":return "还没连续两次确认离水，向前跳，尝试浮起来靠岸。"
        return v+"，调整脱困方向。"
    if n.get('replan')=="clear_aim_gap" and act=="mine_hold":
        return "再调一次就会回到先前被挡住的角度。先清一层叶片，再重新观察。"
    if rc=="daylight_budget" and act.startswith(("turn_","forward")):
        return "白天的搜寻时间已经结束，开始选庇护位置。"+(v or "调整视角")+"，尝试离开有进水风险的区域。"
    if act=="equip_pickaxe" and rc=="continue_shaft":return "挖庇护坑时碰到石头，换木镐继续挖。"
    if rc=="dry_site_before_dusk":return "接近庇护时间，结束白天的活动，选定干地，腾出手准备挖坑。"
    if act in fixed:return fixed[act]
    if rc=="pack_prepare":return "先切换到空手，准备回收工作台。"
    if rc=="pickup_table":return (v or "移动")+"，尝试捡回拆下的工作台。"
    if rc=="pack_table":return "工具已经做好，尝试拆下工作台带走。"
    if act=="equip_air":return "换成空手处理准星下的方块。"
    if act=="mine_hold":
        if rc=="probe_stone":return "这片石壁够大，先用木镐试挖准星下的石头，看看后面有没有露出煤。"
        return "准星下有树叶，先短按清一层，再看能否直接对准原木。"
    if act=="chop":return "准星落在"+dict(log="原木",coal_ore="煤矿",stone="石头",leaves="树叶",dirt="泥土").get(ray,"眼前的方块")+"上，持续采集。"
    if act=="sneak":
        if rc=="sealed_without_torch":return "已经封顶，没有火把。这里按计划蹲伏等待天亮，可通过片段菜单跳到最后一步。"
        if b["sealed"]:return "头顶已经封住，留在庇护里等待。"
        return "暂时蹲下，等待下一次状态更新。"
    if act=="noop":return "这一步没有执行移动或采集。"
    assert v,(i,act)
    if a["pickup_active"]:return v+"，先捡附近掉落的原木。"
    if n.get("release")=="nearer_log":return "新看到的原木明显更近，改选这根，"+v+"。"
    if rc=="finish_detour":return v+"，猎物暂时离开画面，先走完刚才的绕行。"
    if rc=="check_last_sighting":return v+"，回看上次见到猎物的方向。"
    if k=="pickup":return v+"，靠近地上的肉。"
    if n.get('replan') in replan:return replan[n["replan"]]+'，所以'+v+'。'
    if k=="return_surface":return v+"，朝之前看到的地表入口走。"
    if k=="exit":return v+"，试试旁边的出口。"
    if rc=="probe_stone":aim="对准选中的石壁位置"
    elif k=="animal": aim="靠近猎物" if act.startswith(("forward","walk")) else "对准猎物"
    elif k=='log':aim="朝记住的树干位置调整" if n.get("tree_source")=="memory" else "对准选中的树干"
    elif k=="coal_ore":aim="靠近露出的煤矿"
    elif k=="coal_drop":aim="拾取地上的煤炭"
    elif k=='leaves':aim="从树叶附近找树干"
    elif rc=="scout_surface":aim="寻找露在外面的煤矿"
    elif a["day_stage"]=="wood":aim="继续找木头"
    elif a["day_stage"]=="tools":aim="处理工作台"
    elif a["day_stage"] in ("shelter","lighting"):aim="寻找适合庇护的位置"
    else:aim="查看周围的地形"
    if act=="sprint_jump": return "前面选出一段可以加速的路，冲刺跳过去，"+aim+"。"
    if act=="forward_jump" and n.get('mode')=='direct':return "前面有一格高差，尝试跳过去，"+aim+"。"
    if n.get("mode")=="local_astar":return obstacles.get(n.get("obstacle"),"直路不好走")+"，"+v+"，"+aim+"。"
    return v+"，"+aim+"。"


def effect(r):
    b,c=r["before"],r["after"];i=r["row"];act=r["executed"]
    changed=[f"{label} {b[k]:g} → {c[k]:g}" for k,label in items.items() if b[k]!=c[k]]
    if b["hand"]!=c["hand"]:
        h=items.get(c["hand"],dict(air="空手",other="其他物品").get(c["hand"],c["hand"]))
        changed.append("手持变为"+h)
    if i==len(rows)-1:
        return f"{c['ticks']:g} 刻结束，生命 {c['life']:g}，饥饿值 {c['food']:g}。"
    if b["sealed"] and c["life"]!=b["life"]:
        return f"生命 {b['life']:.1f} → {c['life']:.1f}，水平移动 {math.hypot(c['x']-b['x'],c['z']-b['z']):.2f} 格。"
    if act=="place_table" and b["crafting_table"]==c["crafting_table"] and not c["table_near"]:
        return "工作台仍在背包中，附近没有检测到工作台。"
    if act=="place_table" and c['table_near']: changed.append("已检测到身旁的工作台")
    if act=="dig_down" or r["audit"]["day_reason"] in ("settle_shaft","short_dig"):
        changed.append(f"高度 {b['y']:.1f} → {c['y']:.1f}")
    if act in ("dig_down","seal_above") and b["life"]!=c["life"]:
        changed.append(f"生命 {b['life']:g} → {c['life']:g}")
    if c["sealed"]>b["sealed"]:changed.append("任务记录了封顶")
    if changed:return "，".join(changed)+"。"
    if act=="mine_hold":
        t=(rows[i+1]["audit"]["ray"] or {}).get("type")
        if r["audit"]["navigation"].get("replan")=="cut_bank":
            return "下一步检测到上层已经空出。" if rows[i+1]["audit"]["navigation"].get("replan")=="climb_step" else "等待下一次观察，检查上层是否已经挖开。"
        if r['audit']["day_reason"]=="probe_stone":
            return "下一步准星"+dict(stone="仍在石块上。",coal_ore="已经对着煤矿。").get(t,"不再指向石块。")
        return {"leaves":"下一步准星仍是树叶。","log":"下一步已看到原木，可以砍树了。","dirt":"下一步准星落在泥土上。"}.get(t,"下一步准星不再指向树叶。")
    if act=="chop":return "背包中的物品数量暂时没有变化。"
    if act=="attack":return "这一击之后，背包里的肉还没增加。"
    if act=="sneak":
        if r['audit']['day_reason']=='water':
            return "下一步仍在脱困。" if rows[i+1]['audit']['water_escape'] else "下一步已退出脱困状态。"
        return "角色仍在原来的位置。" if math.dist([b[k] for k in 'xyz'],[c[k] for k in 'xyz'])<.05 else "坐标有变化，可在下方查看。"
    if act.startswith(("look","fine_down","fine_up")):return f"俯仰角从 {b['pitch']:.0f}° 变到 {c['pitch']:.0f}°。"
    dx=math.hypot(c["x"]-b["x"],c["z"]-b["z"])
    dy=c["y"]-b["y"];turn=round((c['yaw']-b['yaw']+180)%360-180)
    summary=[]
    if turn: summary.append(f"{'向右' if turn>0 else '向左'}转了 {abs(turn)}°")
    if not turn or dx>=.1:summary.append("水平位置几乎没变" if dx<.05 else f"水平移动 {dx:.2f} 格")
    if abs(dy)>=.1:summary.append(f"{'升高' if dy>0 else '降低'} {abs(dy):.1f} 格")
    if b["air"]!=c["air"]:summary.append(f"空气 {b['air']:g} → {c['air']:g}")
    return "，".join(summary)+"。"

def bearing(r):
    angle=r['before']['yaw']%360
    return ("南","西南","西","西北","北","东北","东","东南")[int((angle+22.5)//45)%8]

lines=[[goal(r)+" · 面朝"+bearing(r),why(r),effect(r)] for r in rows]
assert all(x and "None" not in x for part in lines for x in part)
stops={}
def pin(label,fn,desc=None):
    for r in rows:
        i=r['row']
        if i not in stops and fn(r,r["audit"],r["audit"]["navigation"]):
            stops[i]=(label,desc or lines[i][1])
            return
pin("坑沿退回支撑面",lambda r,a,n:n.get("replan")=="step_off_rim")
pin("避开水边",lambda r,a,n:n.get("bank_reselect"))
pin('微调后清叶',lambda r,a,n:n.get("replan")=="clear_aim_gap" and r["executed"]=="mine_hold")
pin('出生',lambda r,a,n:True,'开局要收集至少十五根原木，再做工作台和工具。' + lines[0][1] + '')
pin('就近采木',lambda r,a,n:n.get('release')=='nearer_log','新看见的原木明显更近，改选这里。差距小于约半格时，教师仍会保留原目标。')
pin('对准露出的树干',lambda r,a,n:n.get('replan')=='aim_trunk')
pin('短按清叶',lambda r,a,n:n.get('clear_leaf') and r['executed']=='mine_hold')
pin('从记忆中找树',lambda r,a,n:n.get('tree_source')=='memory' and r['executed'] not in ('mine_hold','chop'))
pin('收齐原木',lambda r,a,n:r['before']['log']<15<=r['after']['log'],'这一步之后，背包里有了至少十五根原木，达到备木目标。接下来只取做工具需要的份量。')
pin('放置工作台成功',lambda r,a,n:r["executed"]=="place_table" and r["after"]["table_near"] and r["after"]["crafting_table"]<r["before"]["crafting_table"])
pin('收回工作台',lambda r,a,n:r['executed']!='craft_table' and r['after']['crafting_table']>r['before']['crafting_table'])
for i,r in enumerate(rows):
    if not i:continue
    before=rows[i-1]["audit"]["day_stage"]
    a=r["audit"]
    label=None
    if a["day_reason"] in ("pursue_prey","collect_meat","daylight_food_opportunity") and before!="food":
        label="路上遇到目标"
    elif before=="food" and a["day_reason"]=="scout_surface":
        label="恢复找煤"
    if r["after"]["meat"]>r["before"]["meat"]:
        label=f"肉入包 · 共 {r['after']['meat']:g} 块"
    if not a["water_escape"] and rows[i-1]["audit"]["water_escape"]:
        label="结束水中脱困"
    if label:
        stops[i]=(label,lines[i][1])
pin('近处先瞄准',lambda r,a,n:n.get("replan")=="aim_animal")
pin('近处发现猎物',lambda r,a,n:n.get("kind")=="animal")
pin('确认拾取肉类',lambda r,a,n:n.get("hunt_collected") and a["day_reason"]!="scout_surface")
for j,r in enumerate((r for r in rows if r["audit"]["navigation"].get("coal_redirect")=="coal_loop"),1):
    i=r["row"]
    stops[i]=(f"回绕改向 {j}",lines[i][1])
pin('受阻换方向',lambda r,a,n:n.get("coal_redirect")=="coal_blocked")
pin('接近石壁',lambda r,a,n:a["day_reason"]=="approach_stone")
pin('开始找煤',lambda r,a,n:a['day_reason']=='scout_surface','工具已备好，直接出发找煤。途中看见动物才尝试狩猎。')
pin('捡到圆石',lambda r,a,n:r['after']['cobblestone']>r['before']['cobblestone'])
pin('受阻后环视',lambda r,a,n:n.get("replan")=="scan_bank")
pin('试试新方向',lambda r,a,n:n.get("replan")=="new_water_lane")
pin('进入水域',lambda r,a,n:a['day_reason']=='water')
pin('结束水域脱困',lambda r,a,n:r['row']>0 and rows[r["row"]-1]['audit']['water_escape'] and not a['water_escape'],'前一次检查已初步离水，这一步程序退出了水域脱困分支，恢复日程。')
pin('试挖石壁',lambda r,a,n:a['day_reason']=='probe_stone' and r['executed']=='mine_hold')
pin('对准煤矿',lambda r,a,n:a['day_reason']=='exposed_ore' and r['executed']=='chop')
pin('煤炭入包',lambda r,a,n:r['after']['coal']>r['before']['coal'])
pin('封顶计数增加',lambda r,a,n:r['after']['sealed']>r['before']['sealed'])
for name,label in [('chop','首次持续采集'),('craft_planks','开始做木板'),('craft_table','合成工作台'),('craft_sword','制作木剑'),('craft_pickaxe','制作木镐'),('attack','开始攻击'),('eat','尝试进食'),('craft_torch','做火把'),('dig_down','开始挖掘'),('place_torch','尝试照明')]:
    pin(label,lambda r,a,n:r['executed']==name)
for t,name in [(6000,'正午'),(10800,'庇护时间'),(12000,'日落'),(18000,'午夜')]:
    pin(name,lambda r,a,n:r['before']['ticks']>=t)
marks={key:idx for key,_,_,idx,_ in data["bookmarks"]}
for key,label in (("cross","主动过水"),("wet","第一次水中脱困"),("wet2","第二次入水"),("wet3","第三次入水"),("inspect","检查岸壁"),("cut","挖开上层"),("climb","尝试登阶"),("dry","离水确认"),("recover","追踪最后目击点")):
    if key in marks:
        i=marks[key]
        stops[i]=(label,lines[i][1])
for key,label in (("hurt","封顶后首次受伤"),("fatal","生命降至零"),("cow","途中遇牛"),("lastlook","追丢前的目击"),("found","再次看见猎物"),("lost","已寻找至少 800 刻"),("shelterstart","转入庇护阶段")):
    if key in marks:
        i=marks[key]
        stops[i]=(label,lines[i][1])
if "turns" in marks and "leave" in marks:
    left,right=marks["turns"],marks["leave"]
    b=rows[left]["before"]
    drift=max(math.hypot(r["after"]["x"]-b["x"],r["after"]["z"]-b["z"]) for r in rows[left:right])
    stops[left]=("连续转向开始",f"接下来连续转向 {right-left} 步，水平位置离这里最远约 {drift:.2f} 格。可点「结束连续转向」跳过这一段。")
    stops[right]=("结束连续转向",lines[right][1])
    pin("转入寻找干地",lambda r,a,n:a["day_reason"]=="find_dry_site")
if "turns2" in marks and "leave2" in marks:
    left,right=marks["turns2"],marks["leave2"]
    b=rows[left]["before"]
    drift=max(math.hypot(r["after"]["x"]-b["x"],r["after"]["z"]-b["z"]) for r in rows[left:right])
    stops[left]=("换址时再次连转",f"接下来连续转向 {right-left} 步，水平位置离这里最远约 {drift:.2f} 格。")
    stops[right]=("第二段转向结束",lines[right][1])
if "afterhunt" in marks:
    k=marks["afterhunt"]
    stops[k]=("攻击后继续找煤",lines[k][1])
for key,label in (("abandon","结束无进展的追猎"),("drop","落稳检查"),("reject","更换庇护位置"),("inspectwalls","检查侧面"),("dignext","分步补挖"),("recheck","尝试封顶"),("roof","确认头顶遮挡")):
    if key in marks:
        i=marks[key]
        stops[i]=(label,lines[i][1])
stops[len(rows)-1]=('本局结束',lines[-1][2])
chapters=[(i,*stops[i]) for i in sorted(stops)]
print([(r,txt) for r,txt,_ in chapters])

def replace(a,b):
    global html
    assert html.count(a)==1,a
    html=html.replace(a,b)

replace("单局 · 全天教师回放",f"{seed} · 全天教师")
replace("</style>","""
#story{background:#10232a;border-left:4px solid #80ecc3;border-radius:6px;margin:9px 0;padding:9px 14px}
#storyLine{font-size:18px;line-height:1.6;margin:4px 0}
#storyResult{color:#c2d6e9}
#tour{color:#09241e;background:#80ecc3;font-weight:bold;border-color:#80ecc3}
#topics{max-width:100%} #extras{margin-top:8px} #extras summary{color:#9dc8e8}
#showcase{margin:0 auto} #storyAction{color:#ffda94} #counter{font-variant-numeric:tabular-nums}
button:focus-visible,select:focus-visible{outline:2px solid #ffda94}
h1{font-size:22px} body{padding-top:12px}section{padding:10px}
@media(max-width:760px){#storyLine{font-size:16px} #story{padding:7px 9px}}
</style>""")
shortcuts=''.join(f'<a href="#{key}">{label}</a>' for key,label,_,_,_ in sorted(data['bookmarks'],key=lambda m:m[3]) if key in {'abandon','drop','reject','inspectwalls','dignext','recheck','roof','hurt','fatal','cow','lastlook','found','lost','shelterstart','craft','packed','placed','cross','wet','wet2','wet3','inspect','cut','climb','dry','recover','eat','torch','stock','search','hunt','strike','afterhunt','probe','loot','ore','turns','leave','turns2','leave2','seal'})
html=html[:html.index('<h1>')]+f"""<h1>{seed}　全天教师 · 导航与庇护检查</h1><div class="row">直达片段　"""+shortcuts+"""</div>
<p class="muted">「看重点」每 5 秒跳到下一个片段。想看连续动作就点「完整播放」，用 ← → 逐步看。解说按本局教师代码与真实日志编写。</p>
<p hidden id="summary"></p>
<section id="showcase">
<div class="row"><button id="tour">▶ 看重点</button><button id="backKey">上一段</button>
<select id="topics" aria-label="选择解说片段"></select><button id="nextKey">下一段</button>
<span id="counter" class="muted"></span><a href="QUALITY.html">原版回放</a></div>
"""+html[html.index('<div class="row"><button id="prev">'):]
replace('<div class="row" id="events"',"""<details id="extras"><summary>按事件定位 · 画面与走位图例</summary>
<small>蓝色箭头是找煤的大方向，橙圈是目标，黄线是计划路线，蓝点是新落脚点。扇形表示平视时的大致视野，实际可见范围还受角度和方块遮挡影响。</small>
<div class="row"><select id="episode" aria-label="示范轨迹"></select>
<a id="replay">完整原始回放</a>
<label id="only-wrap"><input id="only" type="checkbox">只看本局初筛候选</label></div>
<div id="cases" class="row"></div>
<div class="row" id="events" """)
replace('<small>左右键逐步查看。时间轴定位到最近的已记录决策，图像按宏动作记录。</small>', '</details>')
replace('<div class="row"><strong id="action"></strong><span class="badge" id="badge"></span></div>',"""<div id="story">
<div class="row"><strong id="storyGoal"></strong><span id="storyAction"></span><span class="muted" id="action"></span><span id="badge" hidden></span></div>
<p id="storyLine"></p><div id="storyResult"></div></div>""")
replace('按游戏时间播放</button>','完整播放</button>')
replace("  $('play').textContent = '按游戏时间播放';","  $('play').textContent = '完整播放';\n  $('tour').textContent='▶ 看重点';")
replace('<option value="1" selected>1×</option>', '<option value="0.2">慢看 0.2×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option>')
replace("  forward:'前进',", "  walk_turn_right:'边走边右转', walk_turn_left:'边走边左转', forward_left:'左前走', forward_right:'右前走', strafe_right:'向右横移', fine_down:'向下微调', fine_right:'向右微调', sprint_jump:'冲刺跳', equip_air:'切到空手', forward:'前进',")
replace("  $('step').textContent =", """  narrate(k);
  $('step').textContent =""")
replace("function show(j) {","""const chapters = """+json.dumps(chapters,ensure_ascii=False)+""";
const words = """+json.dumps(lines,ensure_ascii=False)+""";
let keyIndex=0;
function narrate(k) {
  const idx=chapters.findIndex(c=>c[0]>k);
  keyIndex=idx<0?chapters.length-1:Math.max(0,idx-1);
  const [start,headline,guide]=chapters[keyIndex], [goal,why,result]=words[k];
  $('topics').value=String(keyIndex);
  $('counter').textContent=(keyIndex+1)+' / '+chapters.length+' 段';
  $('storyGoal').textContent=goal;
  $('storyAction').textContent=start===k?' · '+headline:'';
  $('storyLine').textContent=start===k?guide:why;
  $('storyResult').textContent='执行后　'+result;
}
function cue(ix){
  stop();
  const i=Math.max(0,Math.min(chapters.length-1,ix));
  show(chapters[i][0]);
}
chapters.forEach(([k,headline],i)=>{
  const time=get(replay[0].rows[k],'before','ticks');
  $('topics').add(new Option(time+' 刻 · '+headline,i));
});
$('topics').onchange=()=>cue(+$('topics').value);
$('backKey').onclick=()=>cue(position===chapters[keyIndex][0]?keyIndex-1:keyIndex);
$('nextKey').onclick=()=>cue(keyIndex+1);
$('tour').onclick=()=>{
  if(timer){stop();return;}
  show(keyIndex===chapters.length-1?0:chapters[keyIndex][0]);
  $('tour').textContent='暂停解说';
  function advance(){
    if(keyIndex>=chapters.length-1){stop();return;}
    timer=setTimeout(()=>{show(chapters[keyIndex+1][0]);advance();},5000);
  }
  advance();
};
function show(j) {""")
replace("get(episode.rows[k],'after','ticks') >= t", "get(episode.rows[k],'after','ticks') > t")
replace("$('play').onclick = () => {\n  if (timer) return stop();", """$('play').onclick = () => {
  if (timer && $('tour').textContent==='暂停解说') stop();
  if (timer) return stop();""")
replace("  if(timer){stop();return;}","  if(timer && $('tour').textContent==='暂停解说'){stop();return;}\n  stop();")
replace("  $('hint').textContent = seal", "  $('hint').hidden=true;\n  $('hint').textContent = seal")
replace("  $('teacher-stage').textContent =", "  $('teacher-stage').hidden=true;\n  $('teacher-stage').textContent =")
replace('<div id="vitals" class="cards"></div>\n<p id="bag-summary" aria-label="执行前背包"></p>\n','')
replace('<div id="path" style=',"""<div id="vitals" class="cards"></div>
<p id="bag-summary" aria-label="执行前背包"></p>
<div id="path" style=""")
(root/'NARRATED.html').write_text(html)
print(len(lines),'decisions,',len(chapters),'highlights')
