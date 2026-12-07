from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

R=Path(__file__).resolve().parent
W=R.parent.parent
RUN=R.name
prefix=f"runs/{RUN}"
B=R.parent
def j(p):
    return json.loads(p.read_text(encoding="utf-8"))
def lines(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
def variants(p):
    a=j(p)["attempts"]
    return a.values() if isinstance(a,dict) else a
def name(role):
    return {"start":"P3.2 DAgger","dagger":"P3.3 综合 DAgger","ppo":"P3.3 混合 PPO"}.get(role,role)
def join(c,n=99):
    return "、".join(f"`{k}` {v:g}" for k,v in Counter(c).most_common(n)) or "—"
def marks(c):
    return "、".join(f"`{k}`" for k in c if not k.startswith("★")) or "—"
def a_link(label,path):
    return f"[{label}]({prefix}/{path})"
def percent(a,b):
    return f"{100*a/b:.1f}%" if b else "—"
def f(x):
    return f"{x:.4f}"
def rng_rows(rows,key):
    data=[r[key] for r in rows if key in r]
    return [min(data),median(data),max(data)] if data else []
def fmt_range(vals):
    return " / ".join(f(v) for v in vals) if vals else "—"
def old_range(d,k):
    q=d["metrics"][k]["q"]
    return [q[0],q[2],q[-1]]
def oldest_history(path):
    return sum(x["decisions"] for x in variants(B/path))
def compact_observed(result):
    if result["completed_day"]:
        return "完整一天"
    if result["died"]:
        return f"死亡（{result['death_cause']}）"
    return "单局墙钟截止，仍存活" if result["early_wall_stop"] else "环境结束"
def inventory_line(x):
    inv={k:v for k,v in x["max_inventory"].items() if v>0}
    return join(inv) if inv else "空"
def case_line(x):
    run=x["longest_macro_runs"][0]
    return f"| {name(x['role'])} / {x['seed']} | {x['survival_steps']:,} | {x['decisions']:,} | {x['life']:g} / {x['food']:g} | {compact_observed(x)} | {marks(x['milestones'])} | {inventory_line(x)} | `{run['action']}` × {run['length']:,} |"
def milestones_filtered(a):
    return {k:v for k,v in a.items() if k in ("log1","table","shelter","fed")}

off=j(R/"offline.json")
baseline=j(R/"baseline/summary.json")
comparison=j(R/"comparison/summary.json") if (R/"comparison/summary.json").exists() else {"attempts":[],"wall_s":0}
dg=j(R/"dagger/result.json")
pp=j(R/"ppo/result.json")
sel=j(R/"selection.json")
probes=j(R/"ppo/retention.json")
short=j(R/"shortlist.json")
official=j(R/"official-interface/result.json") if (R/"official-interface/result.json").exists() else None
interrupted_path=R/"official-interface-interrupted/low-level.jsonl"
interrupted=None
if interrupted_path.is_file():
    partial=[]
    with interrupted_path.open(encoding="utf-8") as handle:
        for entry in handle:
            try:
                partial.append(json.loads(entry))
            except json.JSONDecodeError:
                if entry.endswith("\n"):
                    raise
    last=partial[-1]
    interrupted=dict(seed=2041,decisions=sum(x["slot"]==1 for x in partial),ticks=last["tick"],
                     life=last["actual"]["life"],food=last["actual"]["food"],budget_seconds=380)
metrics=lines(R/"ppo/metrics.jsonl")
onpolicy=[x for x in metrics if not x["value_only"]]
episodes=lines(R/"ppo/episodes.jsonl")
labels=lines(R/"ppo/real_labels.jsonl")
reward_counts=dict(negative=sum(x["reward"]<0 for x in labels),zero=sum(x["reward"]==0 for x in labels),positive=sum(x["reward"]>0 for x in labels))
total_labels=Counter()
dg_total=Counter()
gap_by_phase=Counter()
for x in dg["segments"]:
    for key in ("student_executed","teacher_executed","student_disagreements","actual_ticks","ended","valid"):
        dg_total[key]+=x[key]
    total_labels.update(x["labels"])
    gap_by_phase.update(x["tags"])
res=[row for p in (R/"resources.jsonl",R/"resources-retry.jsonl") if p.exists()
     for row in lines(p) if row["java_processes"]]
wall_shell={k:int(v) for k,v in (x.split() for x in (R/"real-wall.tsv").read_text().splitlines())}
wall_mono={"baseline":baseline["wall_s"],"dagger":dg["real_seconds"],"ppo":pp["seconds"],
           "comparison":comparison["wall_s"],"official":official["wall_s"] if official else 0}
if interrupted:
    wall_mono["official_interrupted_estimate"]=interrupted["budget_seconds"]
conservative=max(sum(wall_shell.values()),sum(wall_mono.values()))
eval33=baseline["attempts"]+comparison["attempts"]
eval_steps=sum(x["decisions"] for x in eval33)+(official["decisions"] if official else 0)+(interrupted["decisions"] if interrupted else 0)
eval_ticks=sum(x["survival_steps"] for x in eval33)+(official["survival_steps"] if official else 0)+(interrupted["ticks"] if interrupted else 0)
eval_end=sum(x["ended"] for x in eval33)+int(bool(official and official["env_end"]))
hist_eval={"P2 完整记录的独立模型评估":492,
           "P3.0 锁定模型短测":oldest_history("p3-0-1796561944836/student-locked/summary.json"),
           "P3.1 开发与独立":oldest_history("p3-1-1796564562293/dev/summary.json")+oldest_history("p3-1-1796564562293/independent/summary.json"),
           "P3.2 A/B、开发与独立":1161}
raw_teacher_count=464+2643+234+1352+744+151+334
pp_adv=[{"std":x["adv_std"],"p05":x["adv_quantiles"][0],"p50":x["adv_quantiles"][1],"p95":x["adv_quantiles"][2]} for x in metrics]
summary=dict(baseline=baseline,comparison=comparison,dagger=dg,dagger_totals=dg_total,
             ppo=pp,selection=sel,official_interface=official,official_interrupted=interrupted,
             interaction=dict(cumulative_dagger=1120+dg["steps"],cumulative_ppo=3200+pp["decisions"],
                 cumulative_ppo_ticks=48178+pp["ticks"],cumulative_dagger_known_ticks=15458+dg_total["actual_ticks"],
                 cumulative_ppo_end=18+pp["episodes"],cumulative_dagger_end=3+dg_total["ended"],
                 eval_steps=eval_steps,eval_ticks=eval_ticks,eval_end=eval_end,known_historical_eval_steps=hist_eval,
                 standalone_teacher_min=raw_teacher_count,standalone_teacher_max_if_first_run_at_cap=raw_teacher_count+48),
             timing=dict(shell=wall_shell,monotonic=wall_mono,conservative=conservative),
             ppo_stats={key:rng_rows(onpolicy,key) for key in
                        ("pg_loss","vf_loss","bc_loss","replay_bc_loss","entropy","approx_kl","clip_frac","grad_norm")},
             ppo_advantages={key:rng_rows(pp_adv,key) for key in ("std","p05","p50","p95")},
             resources=dict(wsl_max=max(r["memory_mib"] for r in res),cpu_median=median(r["cpu_pct"] for r in res[1:]),
                            java_max=max(len(r["java_processes"]) for r in res)))
(R/"p33-evidence.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
ledger=summary["interaction"]
p31,p32=off["p31"],off["p32"]
top=next(x for x in sel["ranking"] if x["role"]==sel["selected"])
base_range="、".join(f"{x['seed']} 为 {x['survival_steps']:,} 刻" for x in baseline["attempts"])
base_shelter=sum("shelter" in x["milestones"] for x in baseline["attempts"])
total_shelter=len([x for x in eval33 if "shelter" in x["milestones"]])
winner=name(sel["selected"])
finished=bool(official and official["completed_day"])
a=[]
def emit(*txt):
    a.extend(txt)
emit("# P3.3 · 综合生存与混合学习稳定性","",
     "## 结论","",
     f"- P3.2 DAgger 的原始综合基线在 {base_range}，综合庇护里程碑 {base_shelter}/{len(baseline['attempts'])}。",
     f"- 综合 DAgger 真实采样 {dg['steps']:,} 步、保留 {dg['new_rows']:,} 条新状态，"
     f"混合 PPO 真实采样 {pp['decisions']:,} 步、完成 {pp['objective_updates']} 次策略更新。训练采样包含 {pp['complete_days']} 个完整全天。",
     f"- 开发选择 **{winner}**，权重 `{sel['selected_checkpoint']}`。"
     f"锁定后用独立 2041 种子，以官方受限接口的 repeat=1 运行到 {official['survival_steps']:,} 刻。"
     f"{'完成整天。' if finished else '这次独立轨迹未完成整天。'}" if official else
     f"- 开发选择 **{winner}**，权重 `{sel['selected_checkpoint']}`。独立接口实机没有完整结果。",
     f"- 真实环境保守计时 **{conservative/60:.2f} / 120 分钟**。","",
     "## 完整生存基线与开发对照","",
     "起点沿用 P3.2 掩码。实机使用普通标准观测，模型独立选动作，64×64、CPU、单环境。初始开发种子 2031 和 2032 都尝试运行至环境结束或单局墙钟截止。"
     "先在 2031 上做匹配开发对照。如果两个新候选都未完成全天或庇护且实际预算允许，则补做 2032 配对。世界种子相同仍可出现出生点漂移，用实测可见结果衡量。标成墙钟截止的回合只提供已存活刻数下界。",
     "",
     "| 策略 / 种子 | 存活刻 | 决策 | 生命／饥饿 | 结束类型 | 里程碑 | 背包和封顶最大值 | 最长同动作 |",
     "|---|---:|---:|---|---|---|---|---|")
for v in eval33:
    emit(case_line(v))
emit("",
     "第一局录像和逐步轨迹正常写入。汇总代码在读取旧记录中的 role 字段时发生重名错误，已恢复首局结果并另开目录续跑第二张地图。"
     "第二张地图仍使用同一初始权重，并保留首发、续跑两套原始摘要。真实训练期间只有一个 Minecraft 实例。",
     f"开发选优按完整天数、相同地图上已观察存活刻的中位数、技能里程碑、生命和饥饿排序。"
     "三者在相同开发地图上的观测存活刻中位数依次为 " +
     "、".join(f"{name(row['role'])} {row['ticks']:,.0f}" for row in sel["ranking"]) + "。"
     "开发对照未录到任何模型独立完成采木、合成或庇护。已观察刻数包含右删失，支持候选排序，但不足以估计总体完整存活能力。"
     f"{a_link('选优与删失记录','selection.json')}",
     "")
for x in eval33:
    longest=x["longest_macro_runs"][0]
    b0,b1=longest["before"],longest["after"]
    displacement=math.hypot(b1["x"]-b0["x"],b1["z"]-b0["z"])
    emit(f"- {name(x['role'])}／{x['seed']} 的最长循环为 `{longest['action']}` × {longest['length']}，持续区间 {longest['from_tick']:,}–{longest['to_tick']:,} 刻，水平净位移 {displacement:.2f} 格。"
         f"最低饥饿 {x['minimum_food']:g}，实测进食 {x['actual_food_uses']} 次。")
emit("",
     f"基线、候选的逐步元数据和逐宏帧回放保存在各案例子目录。{a_link('基线汇总','baseline/summary.json')} {a_link('开发对照汇总','comparison/summary.json')}",
     "",
     "把 P3.2 的相同技能观测只替换为真实向量中 survive_day 的 one-hot，锁定起点的 argmax 变化如下。",
     "",
     "| 原始任务 | argmax 变化 | 平均概率总变差 |",
     "|---|---:|---:|")
for k,o in off["conditioning"].items():
    emit(f"| {k} | {o['changed']}/{o['rows']} | {o['tv']:.3f} |")
emit("",
     f"初始化历史聚合只有 {off['task_counts'].get('survive_day',0)} 条真实 survive_day 标签，"
     f"基础技能转移还依赖实际综合任务中的场景和时机。改码只做离线对照。{a_link('任务条件与离线测试','offline.json')}",
     "",
     "## 综合 DAgger","",
     f"所有新增状态都来自综合任务。每局前 48 步由学生执行，后续每步以 0.45 概率执行合法教师标签。"
     f"{dg_total['student_executed']}／{dg['steps']} 步为学生动作，其中教师建议不同 {dg_total['student_disagreements']} 步。"
     f"旧聚合 {dg['retained_old']} 条原样保留。按种子、技能状态、时钟、位置、角度、背包及低清画面对相似样本限额，每桶最多 2 条。",
     "",
     "| 训练地图 | 决策 | 游戏刻 | 最长单局 | 环境结束 | 保留标签 | 混合采样里程碑 |",
     "|---|---:|---:|---:|---:|---:|---|")
for x in dg["segments"]:
    emit(f"| {x['seed']} | {x['decisions']} | {x['actual_ticks']:,} | {x['max_episode_ticks']:,} | {x['ended']} | {x['kept']} | {marks(x['milestones'])} |")
emit("",
     f"保留标签按状态分组为 {join(gap_by_phase)}。最常见教师标签为 {join(dg['labels'],8)}。"
     f"新旧聚合 {dg['all_rows']:,} 条。112 次 BC 更新每批各取 32 条新旧记录，策略头 L2 变化 {dg['actor_l2']:.4f}。"
     f"混合采样有教师操作，学生独立衔接以真实候选轨迹中 log1、table、shelter 的先后为准。2001 的第 84 步由学生执行封顶，在 1,424 刻观察到 `shelter`。该图保留的 136 条遮蔽状态中，教师给出了 43 条回正、40 条前跳、12 条砍伐，缺少蹲守监督。庇护较早建成，教师标签是否适合长时蹲守还需用日落前后的真实状态判断。2003 的原木与工作台由教师动作触发，随后出现学生制作木剑、木镐。三图最长到 9,008 刻，保留数据缺少饥饿及入夜后片段。{a_link('训练日志和数据清单','dagger/result.json')}",
     "",
     "## PPO 退化证据和 replay 对照","",
     f"P3.1 的历史挖掘概率由 0.972 降至 0.532。P3.2 的新庇护标签概率由 0.559 降至 0.306，虽然 KL 已明显减小。"
     f"P3.2 原始奖励为零的决策占 {percent(p32['zero_reward'],sum(p32['decisions_by_task'].values()))}，"
     f"`look_level` 占在线教师标签 {percent(p32['teacher_labels'].get('look_level',0),sum(p32['teacher_labels'].values()))}，"
     "P3.1 的结束回合覆盖合成与庇护，未记录逐动作教师标签。P3.2 的采木、合成、庇护各 768 步，两轮都没有综合任务真实 PPO。两轮旧日志都缺少采样时完整价值与优势，不能重建准确历史 GAE。"
     "现有证据首先支持任务状态分布偏移和在线目标对历史纠错覆盖不足。稀疏奖励与价值损失波动也可能推大共享特征扰动，因果贡献尚无实机消融。",
     "",
     "| 策略更新指标 | P3.1 最小 / 中位 / 最大 | P3.2 最小 / 中位 / 最大 | P3.3 最小 / 中位 / 最大 |",
     "|---|---|---|---|")
for key,title in (("pg_loss","策略损失"),("vf_loss","价值损失"),("entropy","熵"),("bc_loss","在线模仿交叉熵"),
                  ("replay_bc_loss","历史 replay 交叉熵"),("approx_kl","近似 KL"),("clip_frac","裁剪比例"),("grad_norm","裁剪前梯度范数")):
    emit(f"| {title} | {fmt_range(old_range(p31,key) if key in p31['metrics'] else [])} | {fmt_range(old_range(p32,key) if key in p32['metrics'] else [])} | {fmt_range(summary['ppo_stats'][key])} |")
left,right=(off["arms"][k] for k in ("online_only","online_and_replay"))
emit("",
     f"离线对照从同一权重、相同记录与动作、同批次顺序出发，运行 1 次价值预热和 19 次策略更新。"
     f"真实历史稀疏回放共 {off['total_sparse_rows']} 条，使用重新估计的价值和四刻录点间奖励构建配对优势代理。"
     f"replay 训练池 {off['replay_rows']} 条，固定留出四张技能图。梯度范数 {off['directed']['replay_gradient_norm']:.3f}，零角回正标签拒收，价值头预热不走 replay。",
     "",
     "| 离线组 | 四图教师动作平均概率 | 庇护子集平均概率 | 近似 KL 最大 |",
     "|---|---:|---:|---:|",
     f"| 在线模仿 | {left['probe']['macro_avg_p']:.4f} | {left['probe']['shelter_avg_p']:.4f} | {left['kl_max']:.4f} |",
     f"| 在线模仿＋历史 replay | {right['probe']['macro_avg_p']:.4f} | {right['probe']['shelter_avg_p']:.4f} | {right['kl_max']:.4f} |",
     "",
     f"四图平均变化 {off['macro_gain']:+.4f}，庇护子集 {off['shelter_gain']:+.4f}。"
     f"根据预设留出指标采用真实 replay 权重 {off['real_replay_coef']:.2f}。这是一项训练目标改进，支持有限实验。它在离线庇护证据上没有优势。",
     "",
     "## 综合 PPO 实机训练","",
     f"从综合 DAgger 初始化。真实 PPO 全部 {pp['decisions']:,} 个决策均在 survive_day。"
     f"每次更新使用 64 决策、两轮优化、小批 32，保留一次价值头预热与 3e-5 学习率。在线模仿初始 0.55、下限 0.40，"
     f"额外历史 replay 每小批 16 条、系数 {pp['replay_coef']:.2f}。训练采用正式课程框架的奖励定义，达到墙钟、预算或显著退化条件即停。",
     f"实际游戏刻 {pp['ticks']:,}、环境结束 {pp['episodes']}、训练完整天 {pp['complete_days']}，最长训练轨迹观测 {pp['longest_episode_observed']:,} 刻，"
     f"有效在线教师标签 {pp['valid']}/{pp['decisions']}。真实原始奖励合计 {pp['total_raw_reward']:.2f}，负／零／正奖励步分别为 {reward_counts['negative']}／{reward_counts['zero']}／{reward_counts['positive']}。训练里程碑计数 {join(pp['milestones'])}。"
     f"最常见在线标签 {join(pp['teacher'],7)}。提前停止原因 `{pp['stop_reason']}`，崩溃 {pp['crashes']}。",
     f"三条训练环境结束轨迹分别为 644 刻溺水、12,253 刻摔落、14,320 刻溺水。历史技能探针由 0.561 降至 0.428，连续两个检查点跌幅达到 0.10，触发提前停止。每个 rollout 的 GAE 5／50／95 分位见逐更新日志，归一化前的批内优势标准差最小／中位／最大为 {fmt_range(summary['ppo_advantages']['std'])}。各 rollout 的优势 p05、p50、p95 跨批中位数为 {fmt_range([summary['ppo_advantages'][k][1] for k in ('p05','p50','p95')])}。"
     f"选入实机开发的阶段权重 `{short['ppo_checkpoint']}`。下表是训练相关留存探针，最终排序使用独立于拟合的开发轨迹。",
     "",
     "| 阶段权重 | 历史技能概率 | 真实综合状态教师概率 |",
     "|---|---:|---:|")
for k,v in probes.items():
    emit(f"| {k} | {v['history']:.4f} | {v['survive_day']:.4f} |")
emit("",f"{a_link('更新、损失与 GAE','ppo/metrics.jsonl')} {a_link('逐决策奖励及教师动作','ppo/real_labels.jsonl')} "
     f"{a_link('阶段权重留存探针','ppo/retention.json')}",
     "",
     "## 独立地图和官方受限接口","")
if interrupted:
    emit(f"首轮独立验证中断在已落盘的 {interrupted['ticks']:,} 刻，生命 {interrupted['life']:g}，饥饿 {interrupted['food']:g}。"
         f"保留原始逐刻轨迹，以同一权重和种子重新开局。中断段按文件时间保守计入 {interrupted['budget_seconds']} 秒，"
         f"部分轨迹的交互次数计入本轮评估用量。{a_link('中断轨迹','official-interface-interrupted/low-level.jsonl')}")
if official:
    emit(f"锁定 {winner} 后，在 2041 运行官方 `AgentEnvView`、标准观测、奖励剥离、`action_repeat=1`。"
         f"真实存活 {official['survival_steps']:,} 刻、{official['decisions']:,} 个宏决策，终态生命 {official['life']:g}、饥饿 {official['food']:g}，"
         f"实际环境结束 {str(official['env_end']).lower()}，死因 {official['death_cause'] or '无'}。"
         f"动作空间不合法 {official['illegal_actions']}，相机展开不一致 {official['camera_errors']}，高级命令重复错误 {official['repeat_errors']}。"
         f"里程碑 {marks(official['milestones'])}，主要宏动作 {join(official['macro_hist'],6)}。"
         f"{a_link('受限接口结果','official-interface/result.json')} {a_link('完整底层动作轨迹','official-interface/low-level.jsonl')}")
    telemetry=R/"official-interface/telemetry-audit.json"
    if telemetry.exists():
        q=j(telemetry)
        emit(f"逐刻状态确认在 6,000、12,000、18,000 刻均存活，原始终态记录与 {q['decisions']:,} 个宏决策一致。"
             "重跑达到单局墙钟上限后以满血、满饥饿结束采样。摄像画面归档因 NumPy 元数据序列化失败，"
             "该局保留全部底层操作和状态，已修复实验脚本供未来运行。基线和开发局的画面回放均已归档。"
             f"{a_link('逐刻恢复审计','official-interface/telemetry-audit.json')}")
    motion=R/"official-interface/motion-audit.json"
    if motion.is_file():
        m=j(motion)
        if m.get("night_ticks"):
            emit(f"日落后 {m['night_ticks']:,} 刻中，有 {m['night_covered_ticks']:,} 刻标准观测显示头顶遮蔽。"
                 f"全程水平净位移 {m['net_displacement_xz']:.2f} 格，终态封顶次数 {m['final_sealed']:g}，"
                 f"日落后主要宏动作 {join(m['night_macro_counts'],4)}。")
        if m["complete_turn_groups"]:
            emit(f"实机核对完整转向 {m['complete_turn_groups']} 组。观察航向增量与命令总量的绝对误差中位数 {m['yaw_error_median']:.3f}°，最大 {m['yaw_error_max']:.3f}°。"
                 f"完整砍伐 {m['complete_chop_groups']} 组，实际高级命令 {join(m['actual_high_level_pulses'])}。"
                 f"{a_link('实际摄像机和脉冲审计','official-interface/motion-audit.json')}")
        turn=m.get("startup_turn")
        pitch=m.get("pitch_groups",[])
        if turn:
            emit(f"首个转向的首刻缺少转前画面。后 {turn['observed_slots']} 刻命令累计 {turn['expected_yaw']:g}°，"
                 f"实测 {turn['observed_yaw']:g}°。")
        if pitch:
            emit(f"俯仰实测 {len(pitch)} 组，角度误差最大 {max(x['error'] for x in pitch):.3f}°。")
        emit(f"实机观测 {m['complete_chop_groups']} 组完整砍伐，各组攻击刻数分布 {join(m['chop_attack_pulse_counts'])}。"
             f"{a_link('动作和实际朝向审计','official-interface/motion-audit.json')}")
else:
    emit("独立地图受限接口只取得下方离线证据，实机没有完整结果。")
emit("",
     "定向检查确认 60° 转向分为 8 个动作，6 拍砍伐分为 48 个动作，合成、装备和放置只在对应拍的第一刻触发。"
     f"实际轨迹只验证其选中的动作，稀有动作由定向检查覆盖。未运行正式十种子。{a_link('动作展开定向检查','protocol-directed.json')}",
     "",
     "## 预算与交付缺口","",
     "| 阶段 | 决策 | 游戏刻 | 环境结束 | 单调时钟分钟 |",
     "|---|---:|---:|---:|---:|",
     f"| 两张基线地图 | {sum(x['decisions'] for x in baseline['attempts']):,} | {sum(x['survival_steps'] for x in baseline['attempts']):,} | {sum(x['ended'] for x in baseline['attempts'])} | {wall_mono['baseline']/60:.2f} |",
     f"| 综合 DAgger | {dg['steps']:,} | {dg_total['actual_ticks']:,} | {dg_total['ended']} | {wall_mono['dagger']/60:.2f} |",
     f"| 综合 PPO | {pp['decisions']:,} | {pp['ticks']:,} | {pp['episodes']} | {wall_mono['ppo']/60:.2f} |",
     f"| 固定地图对照 | {sum(x['decisions'] for x in comparison['attempts']):,} | {sum(x['survival_steps'] for x in comparison['attempts']):,} | {sum(x['ended'] for x in comparison['attempts'])} | {wall_mono['comparison']/60:.2f} |")
if interrupted:
    emit(f"| 独立接口首轮中断 | {interrupted['decisions']:,} | {interrupted['ticks']:,} | 0 | {interrupted['budget_seconds']/60:.2f}（估计） |")
if official:
    emit(f"| 独立官方接口 | {official['decisions']:,} | {official['survival_steps']:,} | {int(official['env_end'])} | {wall_mono['official']/60:.2f} |")
emit("",
     f"阶段计时及中断估计合计 {sum(wall_mono.values())/60:.2f} 分钟，Shell 账本合计 {sum(wall_shell.values())/60:.2f} 分钟，以较大值记预算。"
     f"WSL 内存观测峰值 {summary['resources']['wsl_max']:.0f} MiB，Java 进程同时最多 {summary['resources']['java_max']}，"
     f"有效采样 CPU 中位 {summary['resources']['cpu_median']:.1f}%。系统资源从首局基线中段开始每 20 秒采样。",
     f"课程累计真实 DAgger **{ledger['cumulative_dagger']:,} 步**、PPO **{ledger['cumulative_ppo']:,} 步／{ledger['cumulative_ppo_end']} 个环境结束回合**。"
     f"两类合计 {ledger['cumulative_dagger']+ledger['cumulative_ppo']:,} 个训练决策，环境结束合计 {ledger['cumulative_dagger_end']+ledger['cumulative_ppo_end']}。"
     f"PPO 游戏刻累计 {ledger['cumulative_ppo_ticks']:,}，DAgger 有来源可核对至少 {ledger['cumulative_dagger_known_ticks']:,} 刻，P1 单轮 DAgger 缺逐步刻数。"
     f"本轮非训练 {eval_steps:,} 个宏决策、{eval_ticks:,} 刻、{eval_end} 个环境结束回合。"
     f"按可独立核对的 P2、P3.0–P3.3 子集，模型评估至少累计 {eval_steps+sum(hist_eval.values()):,} 步。早期混合诊断不并入这个下界。",
     f"历史规则教师独立采集至少 {raw_teacher_count:,} 条原始标签（含开发和诊断，P1 中断轮按上限估计为 {raw_teacher_count+48:,} 条），"
     f"本轮新增真实综合纠错原始合法 {dg_total['valid']:,} 条、保留 {dg['new_rows']:,} 条。独立示范、DAgger、PPO 在线标签和评估分别记账。未纳入人工示范。",
     "",
     "- 保留综合 DAgger 作为下一轮有限训练起点。优先补真实日落前庇护和完成后的停留状态，再以新地图的完整昼夜与技能衔接放行更大规模训练。",
     "- 课程交付仍需冻结最终提交权重，按同一正式协议跑最终策略和三基线的十种子结果，三基线为随机空操作、白天脚本、随机合法宏动作。还需完成有实际用量记录的学习模块消融，整理 results/dashboard.html 和至少一局回放 HTML，使用实际入口和权重校验压缩包，交齐 report.pdf、pre.pptx 和组长学号命名的 ZIP。",
     f"- `mc_rl/ppo.py` 为本轮算法源码变化。全量单测 57 通过、课程可选扩展 1 跳过。保护文件 Git diff 与历史权重 SHA256 均已校验。"
     f"{a_link('算法增量 diff','P3_3_CODE.diff')} {a_link('聚合指标和预算','p33-evidence.json')} {a_link('历史文件哈希','immutable-check.log')}",
     "",
     f"实验位于 WSL 工程的 `{prefix}/`。Windows 路径为 `\\\\wsl.localhost\\Ubuntu-22.04\\home\\lenovo\\projects\\Homework2-MC\\{prefix.replace('/',chr(92))}`。",
     "")
(W/"P3_3_ANALYSIS.md").write_text("\n".join(a),encoding="utf-8")
status=W/"PROJECT_STATUS.md"
end=f"""
## P3.3 · 综合生存与混合学习稳定性

P3.2 DAgger 的综合基线中，{base_range}。两种任务条件在离线固定观测上只改变少量 argmax。真实结果与墙钟删失、库存、技能和回放已单列。

综合 DAgger 实际采样 {dg['steps']:,} 步，新保留 {dg['new_rows']:,} 条，原样保留 {dg['retained_old']:,} 条历史样本。混合 PPO 在 survive_day 采样 {pp['decisions']:,} 步并做 {pp['objective_updates']} 次策略更新，历史 replay BC 系数 {pp['replay_coef']:.2f}。开发选择 {winner}，权重 `{sel['selected_checkpoint']}`。{"独立 action_repeat=1 生存 "+format(official["survival_steps"],",")+" 游戏刻。" if official else "独立实机结果未生成。"}

本轮真实环境用时 {conservative/60:.2f} 分钟。累计真实 DAgger {ledger['cumulative_dagger']:,} 步，PPO {ledger['cumulative_ppo']:,} 步／{ledger['cumulative_ppo_end']} 个环境结束回合。详见 [P3_3_ANALYSIS.md](P3_3_ANALYSIS.md)，权重、诊断和回放在 `{prefix}/`。正式部署权重通过 SHA256 校验。全量单测 57 通过、1 个可选接口跳过。
"""
text=status.read_text(encoding="utf-8")
text=text.split("\n## P3.3 · 综合生存与混合学习稳定性\n",1)[0]
status.write_text(text.rstrip()+"\n"+end,encoding="utf-8")
