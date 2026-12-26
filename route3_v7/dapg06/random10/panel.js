const panel=document.createElement('aside')
nav.appendChild(panel)
const labels={hunt_scan:"环视寻找动物",hunt_level:"恢复平视",check_drop:"检查掉落物",break_tilt:"摆脱俯仰循环",
  tree_reset:"恢复平视",tree_reposition:"调整采木站位",remember_turn:"转向记忆中的树",
  collect_level:"平视寻找掉落物",collect_face:"朝向砍树位置",collect_move:"靠近原木落点",
  collect_check:"检查是否拾取",collect_ground:"低头找原木",collect_stump:"清理树桩",
  face_path:"看向前方",recover_target:"重新寻找动物",reposition:"调整追击站位",
  loot_face:"朝向掉落位置",pickup:"尝试拾取战利品",resume_pick:"换回木镐",resume_direction:"恢复找矿方向",
  land_scan:"比较不同方向",land_walk:"沿陆地前进",land_align:"转向选定路线",scan_level:"平视地形",
  tree_face:"转向树木",tree_align:"水平对准树干",tree_aim:"调整俯仰角",cut_tree:"尝试砍树",
  tree_clear:"清障",tree_approach:"靠近树木",tree_level:"平视找树",tree_pickup:"尝试拾取原木",
  tree_recheck:"抬头找下一段",abandon_target:"放弃当前目标",remember_tree:"按记忆找树",remember_coal:"按记忆找煤",
  remember_animal:"按记忆找动物",coal_aim:"对准疑似煤矿",rock:"识别岩石",probe:"试挖",
  draw_sword:"拔剑",pursue:"追赶",strike:"攻击",aim:"对准动物",loot:"拾取",surface:"游泳上浮",
  bank_detour:"绕开岸边",edge_turn:"避开陡坎",edge_brake:"临边减速",cactus_back:"远离仙人掌"
}
const actions={forward:"前进",forward_jump:"跳跃前进",turn_right:"右转 15°",turn_left:"左转 15°",turn_right_big:"右转 60°",turn_left_big:"左转 60°",chop:"持续挥击",look_up:"抬头",look_down:"低头",look_level:"平视",sneak:"潜行",back:"后退",attack:"短按攻击",dig_down:"向下挖",seal_above:"封顶",noop:"等待"}
const names={tree:"树木",animal:"动物",coal:"煤矿"}
let lastIndex=-1
function updatePanel(){
 const rows=jobs[at].trace, tick=Math.round(v.currentTime*80)
 let i=0,j=rows.length
 while(j-i>1){let m=(i+j)>>1;if(rows[m][0]<=tick)i=m;else j=m}
 if(i===lastIndex)return
 lastIndex=i
 const [t,m,r,tree,mem,skill,log,meat,coal,torch,hp]=rows[i]
 const seen=tree?(tree[0]==='crown'?'树冠':'树干')+'　像素 ('+tree[1][1]+', '+tree[1][2]+')':'本步无树木标记'
 const known=Object.entries(mem).map(([k,[x,z,age]])=>names[k]+'　('+x+', '+z+')<br><small>'+ (age?age+' 秒前':'刚更新')+'</small>').join('<br>')||'暂无'
 panel.innerHTML='<small>第 '+(i+1)+' 步　·　'+t+' 刻</small><p><strong>'+(labels[r]||r||({shelter:'庇护',tools:'工具',torch:'找煤和火把',hunt:'采木与狩猎',survive_day:'生存'}[skill]))+'</strong><br>'+(actions[m]||m)+'</p><small>树木检测 · 128 × 128</small><p>'+seen+'</p><small>目标估计位置 · X / Z</small><p>'+known+'</p><small>本步结束后</small><p>生命 '+hp+'　原木 '+log+'<br>肉 '+meat+'　煤 '+coal+'　火把 '+torch+'</p><small>位置由画面推算，可能有误差。暂停可逐步查看。</small>'
}
function frame(){updatePanel();if(!v.paused)requestAnimationFrame(frame)}
v.addEventListener('playing',frame)
v.addEventListener('seeked',updatePanel)
v.addEventListener('pause',updatePanel)
for(const [label,dir] of [['上一步',-1],['下一步',1]]){
 const btn=document.createElement('button')
 btn.style.cssText='width:48%;display:inline-block;margin:10px 2% 0 0;text-align:center'
 btn.textContent=label
 btn.onclick=()=>{v.pause();const rows=jobs[at].trace;v.currentTime=rows[Math.max(0,Math.min(lastIndex+dir,rows.length-1))][0]/80}
 nav.appendChild(btn)
}
updatePanel()
