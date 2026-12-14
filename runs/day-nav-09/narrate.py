"""为已封存的 86243 第九版单局回放生成同步文字说明，不调用环境。"""
from pathlib import Path
import json, math, hashlib

root=Path(__file__).resolve().parent
folder=root/'run/000-survive_day-86243'
trace=(folder/'trace.jsonl').read_bytes()
assert hashlib.sha256(trace).hexdigest()==json.loads((folder/'result.json').read_text())['trace_sha']
rows=[json.loads(line) for line in trace.splitlines()]
assert len(rows)==2824 and rows[-1]['after']['ticks']==23998
html=(root/'QUALITY.html').read_text()
data=json.loads(html.split("const data = ",1)[1].split(";\n",1)[0])
ep,=data["episodes"]
assert len(ep["rows"])==len(rows) and ep["seed"]==86243
for i,(view,r) in enumerate(zip(ep["rows"],rows)):
    assert r["row"]==i and view['action']==r["executed"] and view['nav']==r['audit']['navigation']
    for phase in ("before","after"):
        assert view[phase]==[r[phase].get(k) for k in data["state"]]

# Step numbers point to the PRE-action frame. No changes to recorded events.
chapters=[
 (0,"找第一棵树","出生时先看到一团树叶。教师把它当作找树的线索，向右看树干藏在哪边。"),
 (3,"清开视线","树干在右前方，但准星先碰到叶子。短按一下就重新看，避免长按打到后面的方块。"),
 (6,"对准树干","连续清了三次叶子，准星终于落在原木上。现在改成长按，砍完还要看木头有没有进包。"),
 (12,"为什么转来转去","教师记得之前选中的树干。正前方被挡住，侧面又出现另一根原木，它仍试着绕向原目标。"),
 (15,"第一根入包","眼前的原木挡住出口，教师继续砍。看右边的背包变化，这次才真正拿到第一根。"),
 (29,"走过去捡木头","附近有掉落的原木。教师先走过去捡，凑齐三根就足够做基础工具，但还要留备用木料。"),
 (54,"继续找下一棵","背包里有六根，开局目标是十五根。此处拿树叶作线索，继续转头找树干。"),
 (171,"跳上一格","前面有一格高的台阶，上方也有空间。教师直接跳上去接近目标。"),
 (178,"收齐十五根","还差最后一根。砍完这一块，背包从十四根变成十五根，接下来才开始合成。"),
 (179,"做木板和木棍","先把三根原木分三次做成十二块木板。两块木板做木棍，四块做工作台，其余留给工具。"),
 (184,"放工作台","背包里已经有工作台，要放到身边才可以用它做工具。"),
 (185,"做两件工具","先做木剑，下一步做木镐，分别用于狩猎和采矿。背包里还留着十二根原木。"),
 (189,"带走工作台","工具做完了。教师把刚用过的工作台拆下来带走，以后不必特意回到这里。"),
 (190,"出发找食物","肚子还满着，先备好之后需要的食物。教师往前探索，等猎物进入视野。"),
 (229,"发现羊","看到了羊，直走却有障碍。教师先转向绕行，所以羊会暂时离开画面。"),
 (233,"回看羊的位置","刚刚绕路时看丢了羊。教师只能回头看上次发现它的方向，还不知道它现在在哪儿。"),
 (256,"第一次出手","羊进入了攻击距离，木剑也已经拿好。挥剑只能说明发动了攻击，还要看有没有肉进包。"),
 (268,"暂时转去找煤","这一轮找食物的时间到了。教师先换方向找露在地表的煤矿，路上仍会留意动物。"),
 (291,"把羊肉捡起来","发现地上的羊肉，教师先靠近掉落物。这一步结束时，背包里有了第一块肉。"),
 (296,"备够食物","又有羊进入准星。这一步结束时羊肉增加到三块。饥饿值仍是满的，暂时不吃。"),
 (315,"边走边看","有了食物，当前主要找煤做火把。教师边前进边转头，让新的地形进入视野。"),
 (575,"正午仍在找煤","到正午还没有拿到煤。眼前规划出一段能跑的路，教师用冲刺跳加快探索。"),
 (1045,"地面突然变低","教师还在搜寻煤矿。它选了一处绕行落脚点，实际走过去却下降了好几格。"),
 (1047,"落水后改目标","检测到身体处在水中，脱困优先于采煤。还没选出能站的岸边，暂时朝出生点方向转。"),
 (1053,"为什么不挖眼前的煤","这一刻准星确实碰到了煤矿。程序先检查是否还在脱困，所以它继续朝岸边转，没有执行采矿。"),
 (1095,"为什么突然蹲下","程序第一次判定这里可能是干地，先蹲一下确认。下一步又检测到水，连续两次的上岸条件没有满足。"),
 (1174,"到点了却没挖洞","到了预定的庇护时间。但每次决策都先处理落水，程序还没执行到选择庇护地点的那一步。"),
 (1324,"入夜还在跳","空气值回满只能说明可以呼吸。程序还要求连续两次确认身体和脚下都不在水里，才会结束脱困。"),
 (2074,"午夜仍在岸边","教师继续沿用脱困方向。高度在变化，水平位置却几乎没变，跳起和短暂蹲下反复出现。"),
 (2799,"到达全天门槛","角色还活着，已经达到课程的全天存活门槛。游戏继续运行到本局自然结束。"),
 (2823,"这一局结束了","最后一次动作仍是向前跳。角色存活到 23,998 刻，生命和饥饿值都是 20。没有获得煤，也没有封顶或点亮庇护。")
]
items=dict(log='原木',planks='木板',stick='木棍',crafting_table='工作台',wooden_pickaxe='木镐',wooden_sword='木剑',mutton='生羊肉',dirt='泥土')
verbs=dict(forward='向前走',forward_jump='向前跳',sneak='蹲下',turn_left_big='向左大转',turn_right_big='向右大转',turn_left='左转',turn_right='右转',walk_turn_left='边走边左转',walk_turn_right='边走边右转',look_up='抬头',look_down='低头',look_level='恢复平视',forward_left='斜向左前方走',forward_right='斜向右前方走',fine_right='向右微调',fine_down='向下微调',sprint_jump='冲刺跳',strafe_right='向右横移')
fixed=dict(craft_planks='把一根原木拆成四块木板，备好合成材料。', craft_stick='用两块木板做四根木棍，准备做工具柄。',craft_table='用四块木板合成一张工作台。',place_table='把工作台放到身边，接下来要在旁边做工具。',craft_sword='在工作台旁做木剑，准备狩猎。',craft_pickaxe='在工作台旁做木镐，准备采煤。',equip_sword='羊已经进入准星，先拿出木剑。',attack='准星对着近处的羊，挥剑攻击。')
replan=dict(scan_horizon='走了一段路，顺便看看旁边有没有新的目标',inspect_ground='还没看清前面的落脚处，先确认地面',inspect_ceiling='准备跳台阶，先看头顶有没有挡住',aim_leaves='视野被近处的叶子夹住，先对准叶片',check_flank='直路受阻，先看看树干旁边还有没有路',lift_gaze='刚才镜头朝下，抬起来看远处',yaw_conflict='刚才连续左右来回转，先解除旧目标',no_progress='这条路线一直没有进展，先换个方向')
obstacles=dict(wall='直路被挡住',bypass='继续走刚才选的绕行路线',corner='前面有拐角',drop='前面有落差',unseen='落脚处还没看清',liquid='前方有水或其他液体')

def why(r):
    i=r["row"]; a=r["audit"]; n=a["navigation"]; b=r["before"]; act=r["executed"]
    rc=a["day_reason"]; k=n.get("kind"); ray=(a["ray"] or {}).get("type"); v=verbs.get(act)
    if rc=="water":
        if act=="sneak":
            return "刚判定一次可能上岸，蹲下等下一次确认。这里还没有封顶。"
        if act=="forward_jump":
            if not a["bank"]: return "还没有岸边目标，先朝出生点方向向前游。"
            if rows[i-1]["audit"]["dry_steps"]: return "刚才蹲下后没通过第二次确认，继续向前跳，试着上岸。"
            if ray=="coal_ore":return "看见了煤，但程序还在优先脱困，先继续向前跳。"
            if b['air']<299:return "还没恢复到满空气，向前跳，试着浮出水面。"
            if b["stuck"]>=1:return "前一步没走出多远。脱困还没结束，继续沿原方向向前跳。"
            return "空气回满了，但程序还没连续两次确认离水，继续向前跳。"
        if ray=="coal_ore":return v+"。虽然准星碰到了煤，脱困逻辑仍优先于挖煤。"
        return v+("，沿选定的脱困方向尝试靠岸。" if a["bank"] else "，还没有岸边目标，先朝出生点方向调整。")
    if act in fixed: return fixed[act]
    if rc=="pack_prepare":return "工作台在准星下，准备切到空手拆台。"
    if rc=="pack_table":return "工具已齐，继续拆工作台，准备带走。"
    if act=="equip_air":return "准星对着"+("树叶" if ray=="leaves" else "原木")+"，先换成空手再清理。"
    if act=="mine_hold":
        assert ray=="leaves"
        return ("上一拍后同一处还是叶子，再短按一次。" if n.get("leaf_attempt")==2 else "叶子挡住视线，短按清一层，再看准星落在哪里。")
    if act=="chop":
        assert ray=="log"
        return "眼前的原木挡住出口，尝试砍开。" if n.get("replan")=="clear_exit" else "准星已经对着原木，按住采集，尝试砍下这块木头。"
    assert v, (i,act)
    if a["pickup_active"]:return v+"，先捡附近掉落的原木。"
    if i==0:return "树叶就在眼前，先向右转一大步，看看树干在哪儿。"
    if rc=="finish_detour":return v+"，羊暂时离开画面，先走完刚才的绕行。"
    if rc=="check_last_sighting":return v+"，回看上次见到羊的方向。"
    if k=="pickup":return v+"，靠近地上的羊肉，等它进入背包。"
    if n.get('replan') in replan:return replan[n["replan"]]+'，所以'+v+'。'
    if k=="return_surface":return v+"，朝之前看到的地表入口走。"
    if k=="exit":return v+"，尝试从旁边能站立的地方走出去。"
    if k=="animal": aim="靠近羊" if act.startswith(("forward","walk")) else "把羊对到准星附近"
    elif k=='log':aim="朝记住的树干位置调整" if n.get("tree_source")=="memory" else "对准选中的树干"
    elif k=='leaves':aim="从树叶附近找树干"
    elif rc=="scout_food":aim="看看附近有没有猎物"
    elif rc=="scout_surface":aim="寻找露在外面的煤矿"
    else:aim="继续找木头"
    if act=="sprint_jump": return "前面选出一段可以加速的路，冲刺跳过去，继续找煤。"
    if act=="forward_jump" and n.get('mode')=='direct':return "前方有一格高差，向前跳上去，"+aim+"。"
    if n.get("mode")=="local_astar":
        return obstacles.get(n.get("obstacle"),"直走不够稳妥")+"，"+v+"，"+aim+"。"
    if k=="leaves" and act=="turn_right_big" and not n.get("mode"):return "到了树叶附近还没锁定树干，向右转一大步继续找。"
    if k=="log" and act.startswith(("look","fine")):return v+"，让准星靠近选中的原木。"
    return v+"，"+aim+"。"

def effect(r):
    b,c=r["before"],r["after"];i=r["row"];act=r["executed"]
    changed=[f"{label} {b[k]:g} → {c[k]:g}" for k,label in items.items() if b[k]!=c[k]]
    if b["hand"]!=c["hand"]:
        h=items.get(c["hand"],dict(air="空手",other="其他物品").get(c["hand"],c["hand"]))
        changed.append("手持变为"+h)
    if i==2823: return "23,998 刻自然结束，生命 20，饥饿值 20。脱困仍未结束。"
    if act=="place_table" and c['table_near']: changed.append("已检测到身旁的工作台")
    if changed:return "，".join(changed)+"。"
    if act=="mine_hold":
        next_ray=(rows[i+1]["audit"]["ray"] or {}).get("type")
        return {"leaves":"下一步准星仍是树叶。","log":"下一步已看到原木，可以砍树了。","dirt":"下一步准星落在泥土上。"}.get(next_ray,"下一步准星不再指向树叶。")
    if act=="chop":return "这一步还没捡到"+("工作台。" if r['audit']['day_reason']=="pack_table" else "新的原木。")
    if act=="attack":return "这一击之后，背包里的肉还没增加。"
    if act=="sneak":return "下次检查又没通过，离水计数清零。"
    if act.startswith(("look","fine_down")):return f"俯仰角从 {b['pitch']:.0f}° 变到 {c['pitch']:.0f}°。"
    dx=math.hypot(c["x"]-b["x"],c["z"]-b["z"])
    dy=c["y"]-b["y"];turn=round((c['yaw']-b['yaw']+180)%360-180)
    summary=[]
    if turn: summary.append(f"{'向右' if turn>0 else '向左'}转了 {abs(turn)}°")
    if not turn or dx>=.1:summary.append("水平位置几乎没变" if dx<.05 else f"水平移动 {dx:.2f} 格")
    if abs(dy)>=.1:summary.append(f"{'升高' if dy>0 else '降低'} {abs(dy):.1f} 格")
    if b["air"]!=c["air"]:summary.append(f"空气 {b['air']:g} → {c['air']:g}")
    return "，".join(summary)+"。"

def goal(r):
    b=r['before'];a=r['audit']
    if a['day_reason']=='water':return f"尝试上岸 · 连续离水确认 {a['dry_steps']}/2"
    if a['day_stage']=='wood':return f"开局备木 · 已有 {b['log']:g}/15 根"
    if a['day_stage']=='tools':return "合成工具与回收工作台"
    if a['day_stage']=='food':return f"寻找食物 · 已有 {b['meat']:g} 块肉"
    if a['day_reason']=='clear_view':return "清理视线 · 继续找煤"
    return "寻找煤矿 · 准备做火把"

lines=[[goal(r),why(r),effect(r)] for r in rows]
assert all(x and "None" not in x for part in lines for x in part)
assert all(rows[r["row"]+1]["audit"]["dry_steps"]==0 for r in rows if r["executed"]=="sneak")
assert all(b[0]>a[0] for a,b in zip(chapters,chapters[1:]))
assert sum(r["executed"]=="mine_hold" for r in rows[3:6])==3
assert rows[178]["after"]["log"]==15 and rows[296]["after"]["mutton"]==3
assert all(r["audit"]["day_reason"]=="water" for r in rows[1047:])

def replace(a,b):
    global html
    assert html.count(a)==1,a
    html=html.replace(a,b)

replace("86243 · 全天教师回放","86243 · 全天教师中文解说")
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
html=html[:html.index('<h1>')]+"""<h1>86243　跟着教师过一天</h1>
<p class="muted">「看重点」每 5 秒跳到下一个片段。想看连续动作就点「完整播放」，用 ← → 逐步看。解说按本局教师代码与真实日志编写。</p>
<p hidden id="summary"></p>
<section id="showcase">
<div class="row"><button id="tour">▶ 看重点</button><button id="backKey">上一段</button>
<select id="topics" aria-label="选择解说片段"></select><button id="nextKey">下一段</button>
<span id="counter" class="muted"></span><a href="QUALITY.html">原版回放</a></div>
"""+html[html.index('<div class="row"><button id="prev">'):]
replace('<div class="row" id="events"',"""<details id="extras"><summary>按事件定位 · 画面与走位图例</summary>
<small>橙圈是目标，黄线是计划路线，蓝点是新落脚点。扇形表示平视时的大致视野，实际可见范围还受角度和方块遮挡影响。</small>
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

