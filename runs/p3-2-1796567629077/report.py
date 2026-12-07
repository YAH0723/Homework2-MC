"""Format P3.2 documentation from the measured run evidence."""
from pathlib import Path
from collections import Counter
import json

R=Path(__file__).resolve().parent
top=R.parent.parent
name=R.name
link=f"runs/{name}"
e=json.loads((R/"p32-evidence.json").read_text())
ab=e["ab"]
mask=e["mask"]
dag=e["dagger"]
dt=dag["totals"]
ppo=e["ppo"]
old=e["previous_ppo"]
res=e["resources"]
marks=e["dev_by_candidate"]
ind=e["ind_summary"]
sel=e["selected"]
ledger=e["ledger"]
ret=e["retention"]

def link_to(label,p):
    return f"[{label}]({link}/{p})"
def fraction(k,n):
    return f"{100*k/n:.1f}%" if n else "—"
def count_map(x,limit=None):
    return "、".join(f"`{k}` {v}" for k,v in Counter(x).most_common(limit)) if x else "—"
def fmt_milestones(x,include_bonus=False):
    return "、".join(f"`{k}`" for k in x if include_bonus or not k.startswith("★")) or "—"
def display(role):
    return {"initial":"P3.1 DAgger＋新掩码","dagger":"P3.2 DAgger","ppo":"P3.2 混合 PPO"}.get(role,role or "未选出")
def stat_range(group,k):
    return " / ".join(f"{x:.4f}" for x in group.get(k,[])) or "—"
def sprint(s):
    return f"{s:.2f}"
def experiment_case(e):
    return f"| {display(e['candidate'])} | {e['task']} / {e['seed']} | {e['decisions']} | {fmt_milestones(e['milestones'])} | " \
           f"{'是' if e['goal_met'] else '否'} | {e['collected'].get('log',0):g} | " \
           f"{e['ineffective_repeated']}/{e['decisions']} | {count_map(e['ineffective_hist'],2)} | {e['longest_turn_streak']} | " \
           f"{e['death_cause'] or ('技能完成' if e['goal_met'] else ('环境自然结束' if e.get('ended') else '到短测上限'))} |"
def effect_summary(d,c):
    if d["complete"]>c["complete"] or d["progress"]>c["progress"]:
        return "开发地图的真实进展增加"
    if d["complete"]<c["complete"] or d["progress"]<c["progress"]:
        return "固定开发地图上的技能进展退化"
    return "开发地图上的成功数和进展数持平"

pair=mask["metrics"]
original,masked=pair["original"],pair["zero"]
pre=json.loads((R/"pretraining-audit.json").read_text())
off=json.loads((R/"mask-offline.json").read_text())
prev_archive=pre["archived_logits"]
dag_before=ret["models"]["initial"]
dag_after=ret["models"]["dagger"]
ppo_role=ret["ppo_candidate"]
qualified=ret["models"][ppo_role] if ppo_role else None
idx={"initial":"P3.1 DAgger＋新掩码","dagger":"P3.2 DAgger","ppo":"P3.2 混合 PPO"}
if not mask["adopt"]:
    idx["initial"]="P3.1 DAgger 原掩码"
primary=sel["weights"]
direct=link_to("证据汇总","p32-evidence.json")
if ind["progress"]>=2:
    go=f"{display(sel['selected'])} 在 {ind['progress']}/{ind['n']} 张新地图有实际技能进展，建议用该权重进入有界的 survive_day 试训练。"
elif ind["progress"]:
    go=f"{display(sel['selected'])} 只在 {ind['progress']}/{ind['n']} 张新地图有实际技能进展，建议用该权重做短窗口的综合任务适配，保留当前回退点。"
else:
    go=f"{display(sel['selected'])} 是本轮开发参考权重。独立地图 {ind['progress']}/{ind['n']} 有进展，综合试验应限于验证任务条件与早期技能迁移。"
h=[]
def add(*lines):
    h.extend(lines)
add("# P3.2 · 动作掩码、跨地图 DAgger 与稳定混合训练","",
    "## 结论","",
    f"- 零效果掩码在两组匹配短测把水平回正从 **{original['zero']} 次降到 {masked['zero']} 次**，无效重复比例 {original['repeated']*100:.1f}%→{masked['repeated']*100:.1f}%。"
    "这属于策略动作约束。两种掩码均无技能里程碑，新掩码仍会重复攻击。",
    f"- DAgger 在 6 张地图采样 **{dt['decisions']} 步**，保留 **{dag['new_selected']}** 条新增状态。"
    f"{effect_summary(marks['dagger'],marks['initial'])}，选优后的独立证据见下文。",
    f"- PPO 完成 **{ppo['decisions']:,} 步、{ppo['updates']} 次策略更新**。"
    f"{effect_summary(marks['ppo'],marks['dagger'])}。{go}",
    f"- 推荐研究权重为 `{primary}`。真实阶段按单调时钟合计 **{e['python_wall_sum']/60:.2f} 分钟**。",
    "",
    "## 动作空间受控比较","",
    "对照双方使用同一份 P3.1 DAgger 权重。学生模型用标准观测中的归一化 pitch，只在该值严格等于零时屏蔽 `look_level`。近水平但仍能回正的角度继续合法。原环境动作表及其他宏动作保持原样。旧模型缺少此配置时保持原掩码。训练和推理共用有效掩码，BC 与 DAgger 筛掉不兼容教师标签，PPO 模仿损失忽略这些标签。",
    "",
    f"离线回放包含 {off['rows']} 条真实观测，其中 {off['pitch_zero_count']} 条水平。同一 P3.1 DAgger 权重在这批水平观测上的两种掩码 argmax 均无回正，原掩码对同一批状态随机选择的理论期望为 {off['methods']['original']['expected_sample_zero_look']:.2f} 次。{off['methods']['zero']['original_label_compatibility']}/{off['rows']} 条历史教师标签兼容新掩码。",
    f"另核对 P3.1 当时的学生原始 logits，确定性选择有 {prev_archive['zero_level_argmax']} 次水平回正，按保存的概率在固定状态上反复采样，期望 {prev_archive['zero_level_stochastic_expected']:.2f} 次。它无法预测换动作后的状态分布。本轮确定性实机对照没有引入随机扰动。",
    "",
    "| 地图 | 掩码 | 决策 | 水平回正 | 无效重复 | 重复动作 | 技能里程碑 |",
    "|---|---|---:|---:|---:|---|---|")
for k,c in ab.items():
    add(f"| {c['task']} / {c['seed']} | {'原掩码' if k.startswith('original') else '新掩码'} | {c['decisions']} | {c['zero_level']} | {c['pointless_total']} | {count_map(c['pointless'])} | {fmt_milestones(c['milestones'])} |")
add("",
    "无效重复的统计定义为同一宏动作相邻重复，水平与垂直位移均小于 0.15、相机变化小于 0.1°，且无背包变化、封顶状态变化或里程碑。排除封顶后的有效蹲守。砍伐、挖掘和攻击可能需要连续动作，此指标只用于轨迹诊断。",
    f"按预定判据采用新掩码。两对短测里均未出现里程碑计数下降，且无效重复占比降低 {(original['repeated']-masked['repeated'])*100:.1f} 个百分点。同一个世界种子的实际坐标有出生点偏移，采木两次相距 2 格，庇护两次相距约 3.6 格（水平距离）。总重复率的差异只作开发信号。零效果回正归零由动作掩码直接保证，实机仍观察到攻击循环。{link_to('A/B 原始日志和回放','mask-ab/summary.json')} {link_to('旧 logits 与掩码一致性检查','pretraining-audit.json')}",
    "",
    "## 跨地图 DAgger","",
    f"初始化候选来自 `runs/p3-1-1796564562293/dagger/bc.pt`。每个地图前 44 步由学生执行，之后兼容教师标签以 0.40 概率执行。"
    f"累计 {dt['student_executed']} 步学生、{dt['teacher_executed']} 步教师。教师标签合法 {dt['valid']}/{dt['decisions']}，"
    f"学生执行且教师建议不同 {dt['student_disagreements']} 步。教师实际执行了 {dt['teacher_disagreements_executed']} 次与学生不同的动作，"
    f"其中 {dt['teacher_disagreements_with_effect']} 次观察到移动、相机、背包或里程碑变化。这项代理指标包括转向，不能直接代表完成技能。",
    f"显式保留旧聚合文件的全部字节。{dag['retained_rows']}/{dag['original_rows']} 条旧样本兼容。新版按任务、种子、失败类型、教师动作、粗位置和朝向、"
    f"背包及低分辨率画面分桶，每桶最多保留 2 条，保留 {dag['new_selected']}/{dt['decisions']} 条并存全部原轨迹。"
    f"新旧合计 {dag['combined_rows']} 条，新增来自 {dag['unique_buckets']} 个状态桶和 {dag['optimization_strata']} 个拟合分层。"
    f"拟合 96 次，每批新旧各 32 条，类别权重使用频率倒数平方根。首末损失 {dag['fit_losses'][0]:.3f}→{dag['fit_losses'][-1]:.3f}，策略头 L2 变化 {dag['actor_delta']:.4f}。",
    "",
    "| 任务 / 种子 | 步数 | 学生执行 | 保留 | 学生执行且教师建议不同 | 实际里程碑 |",
    "|---|---:|---:|---:|---:|---|")
for x in dag["segments"]:
    add(f"| {x['task']} / {x['seed']} | {x['decisions']} | {x['student_executed']} | {x['kept']} | {x['student_disagreements']} | {fmt_milestones(x['milestones'])} |")
add("",
    f"新增保留标签按动作统计为 {count_map(dag['label_hist'])}。采木目标对准、砍伐后恢复与转向恢复分开记录。"
    f"保留标签中的主要失败或技能分组为 {count_map(dag['kept_by_failure'])}。合成 1904 中，学生砍得原木，教师制作木板，学生随后制作并放置工作台。庇护 1905 的关键挖掘和封顶由执行教师标签时触发，学生之后达到停留里程碑。学生单独能力以实机开发和新地图短测为准。"
    f"{link_to('分地图日志、标签分布及拟合记录','dagger/result.json')} {link_to('保留样本的任务和失败类型','dagger/selected-strata.json')}",
    "",
    "## 混合 PPO 稳定性","",
    "上一轮 PPO 后历史挖掘纠错概率 0.972→0.532。复核上一轮逐更新记录后，把学习率从 1e-4 降为 3e-5，"
    "维持 rollout 64、两轮优化、小批 32、预热 1 个 rollout，初始模仿系数 0.55、每次 0.98 衰减、下限 0.40。"
    "沿用现有任务奖励和优化器实现。单环境按 192 步配额轮换采木、合成、庇护，课程统计仍逐回合记录，实际任务顺序由配额固定。"
    "地图边界未结束的轨迹按截断处理并从旧地图的末观测自举，和环境结束回合分开记账。",
    "",
    "| 更新指标 | P3.1 最小 / 中位 / 最大 | P3.2 最小 / 中位 / 最大 |",
    "|---|---|---|")
for key,title in (("pg_loss","策略损失"),("vf_loss","价值损失"),("bc_loss","模仿损失"),("approx_kl","近似 KL"),("clip_frac","裁剪比例"),("bc_valid_frac","有效教师标签比例"),("bc_acc","在线模仿准确率"),("entropy","动作熵"),("grad_norm","裁剪前梯度范数")):
    add(f"| {title} | {stat_range(old['actor_table'],key)} | {stat_range(ppo['metric_ranges'],key)} |")
add("",
    f"P3.1 PPO 环境结束回合合成 3、庇护 5，回合回报中位 {old['episode_returns']['return_'][1]:.1f}，历史日志有有效标签占比但无逐动作教师标签。"
    f"P3.2 有效在线教师标签 {ppo['valid']}/{ppo['decisions']}，在线采样有 {ppo['episode_success'].get('shelter',0)} 个庇护回合完成，其余任务未完成。奖励合计包含密集奖励和里程碑，任务间奖励量纲不同。"
    f"本轮实际 {ppo['updates']} 次策略更新，训练指标均为{'有限值' if ppo['finite'] else '存在非有限值'}，记录 {ppo['planned_truncations']} 次配额截断与 {ppo['crashes']} 次崩溃。",
    "",
    "| 任务 | 决策 | 环境结束 | 累计真实奖励 | 主要有效教师标签 | 实际里程碑计数 |",
    "|---|---:|---:|---:|---|---|")
for task in ("wood","craft","shelter"):
    add(f"| {task} | {ppo['decision_tasks'].get(task,0)} | {ppo['episodes_tasks'].get(task,0)} | {ppo['reward_totals'][task]:.1f} | "
        f"{count_map(ppo['teacher_labels_by_task'][task],4)} | {count_map(ppo['milestones_by_task'][task])} |")
add("",
    "每 384 步和末轮保留训练权重。离线只用于从 PPO 阶段权重中选一个进入匹配开发。选择指标为历史庇护纠错教师动作概率与本轮新增纠错按地图、任务平均后的概率。"
    "这些是训练相关探针，不作为泛化分数。下表列出历史挖掘与新数据的分任务能力保留情况，完整探针包含分标签分母与相对 PPO 初始化的策略头参数变化。",
    "",
    "| 权重 | 历史庇护挖掘概率 | 新采木 / 合成 / 庇护教师动作概率 | 保留指标 |",
    "|---|---:|---|---:|")
def ppt(x):
    return f"{x:.3f}" if x is not None else "—"
for key,item in ret["models"].items():
    if key=="initial_original":
        continue
    add(f"| {idx.get(key,key)}{'（进入开发）' if key==ppo_role else ''} | {ppt(item['historic_shelter_p'])} | "
        f"{' / '.join(ppt(item['new_task_mean'].get(t)) for t in ('wood','craft','shelter'))} | {ppt(item['retention'])} |")
last_key=max(k for k in ret["models"] if k.startswith("step-"))
last_probe=ret["models"][last_key]
add("",
    f"历史挖掘标签的教师动作概率从训练前 {dag_after['historic_shelter_p']:.3f} 变为开发快照的 {qualified['historic_shelter_p']:.3f}、末轮的 {last_probe['historic_shelter_p']:.3f}。"
    f"新庇护纠错探针从 {dag_after['new_task_mean']['shelter']:.3f} 降至 {qualified['new_task_mean']['shelter']:.3f}，末轮为 {last_probe['new_task_mean']['shelter']:.3f}。"
    "本轮逐更新 KL 降低，庇护纠错动作在部分状态上的概率仍随训练下降。"
    f"开发用 PPO 快照相对其 DAgger 初始化的策略头 L2 变化 {qualified['actor_head_l2_vs_dagger']:.4f}。完整{link_to('PPO 配置','ppo/config.json')}、{link_to('更新曲线','ppo/metrics.jsonl')}、{link_to('逐步标签和奖励','ppo/real_labels.jsonl')}、{link_to('快照探针和任务条件','retention.json')}。",
    "",
    "## 开发评估与新地图验证","",
    "开发地图固定为 1931、1932、1933。每项确定性运行，步长 8、上限 85。同任务内轮换运行顺序。"
    "开发选择按技能完成数、有进展地图数、真实任务里程碑数、原木获得、无效重复依次比较。Minecraft 同种子可产生小范围出生点漂移，轨迹保留实测坐标。独立种子 1941、1942、1943 在权重选定后才运行。未使用正式十种子。",
    "",
    "| 权重 | 地图 | 决策 | 真实里程碑 | 完成 | 获得原木 | 无效重复 | 主要重复 | 最长连续转向 | 结束原因 |",
    "|---|---|---:|---|---|---:|---:|---|---:|---|")
for v in e["development"]:
    add(experiment_case(v))
add("")
for role,row in marks.items():
    add(f"- {display(role)} 开发完成 {row['complete']}/{row['n']}，有进展 {row['progress']}/{row['n']}，获得原木 {row['logs']:g}，无效重复 {row['ineffective']}/{row['steps']}（{fraction(row['ineffective'],row['steps'])}）。")
add(f"- 开发选中 **{display(sel['selected'])}**。{link_to('选优记录','selection.json')}","",
    "| 锁定权重 | 独立地图 | 决策 | 真实里程碑 | 完成 | 获得原木 | 无效重复 | 主要重复 | 最长连续转向 | 结束原因 |",
    "|---|---|---:|---|---|---:|---:|---|---:|---|")
for v in e["independent"]:
    add(experiment_case(v))
add("",f"独立验证完成 {ind['complete']}/{ind['n']}，实际进展 {ind['progress']}/{ind['n']}。"
    f"表中无效重复按物理零进展分类。连续转向会改变相机，所以需要单看最长转向序列；85 步全转向也可能有很低的物理无效重复。1931 采木中，新 DAgger 与 PPO 分别有 82/85、77/85 步选蹲伏，均未采到木。1932 合成中，新 DAgger 的 85 步都在转向，PPO 有 72 步前进但没有拿到原木。减少零效果动作以后，非任务相关的蹲伏、转向或前进仍是主要瓶颈。实机样本量仅支持对这些地图的结论。{link_to('开发评估回放索引','dev/summary.json')} {link_to('独立验证回放索引','independent/summary.json')}",
    "",
    "## 综合生存训练安排","",
    "`PolicyAgent` 与 `submission.py` 缺省用 `survive_day`；任务条件位于标准向量的任务 one-hot。"
    "用同一真实观测只替换该编码，下面记录入选权重的离线 argmax 变化。模拟改码行只用于探针，未用作训练标签。",
    "",
    "| 原始技能任务 | 改成综合任务编码后的 argmax 变化 | 平均概率总变差 |",
    "|---|---:|---:|")
for task,q in ret["conditioning"]["source_row_counterfactual"].items():
    v=q[sel["selected"]]
    add(f"| {task} | {v['changed_top1']}/{v['n']} | {v['mean_tv']:.3f} |")
cond=ret["conditioning"]["dataset_task_counts"]
add("",
    f"实际聚合训练集中 `survive_day` 标签 {cond.get('survive_day',0)} 条，"
    "单技能任务的成绩不能代替综合任务。下一轮可从锁定权重开始，在真正的综合任务观测上加入规则教师标签，继续回放单技能数据并保留其原任务编码。"
    "建议先试独立非正式种子上的白天早段采木、合成和进入庇护三个节点，再用有限的完整综合回合检查日落、午夜、吃食与生存。"
    "综合回合当前上限 24,000 游戏刻，成功按正式存活口径记录，同时独立统计课程计分中的采木、工作台、封顶和饥饿。"
    "首轮可以两张训练图合计最多 512 决策做早段综合任务标签，采用本轮单环境、8 刻重复和确定性短测设置。按本轮 PPO 的游戏刻吞吐估算，24,000 刻约需 14–15 分钟，实际耗时随宏动作和重置变化。", "",
    "## 资源、预算和产物","",
    f"| 阶段 | 决策 | 游戏刻 | 环境结束回合 | 真实墙钟 |",
    "|---|---:|---:|---:|---:|")
for k,label,steps,ticks,ends in (
    ("mask_ab","掩码实机短测",sum(x["decisions"] for x in ab.values()),sum(x["survival_steps"] for x in ab.values()),sum(bool(x.get("ended")) for x in ab.values())),
    ("dagger","DAgger",dt["decisions"],dt["game_ticks"],dt["natural_episodes"]),
    ("ppo","混合 PPO",ppo["decisions"],ppo["ticks"],ppo["natural_episodes"]),
    ("dev","开发评估",sum(x["steps"] for x in marks.values()),sum(x["ticks"] for x in marks.values()),sum(x["ended"] for x in marks.values())),
    ("independent","独立验证",ind["steps"],ind["ticks"],ind["ended"]),
):
    add(f"| {label} | {steps:,} | {ticks:,} | {ends} | {e['python_wall'].get(k,0)/60:.2f} 分钟 |")
add("",
    f"以上各段用 Python 单调时钟记录，合计 {e['python_wall_sum']/60:.2f}/90 分钟。外层 Shell 计数合计 {e['wall_sum']/60:.2f} 分钟，预算核算采用较大的数值。按阶段单调时钟，DAgger {dt['decisions']/e['python_wall']['dagger']:.2f} 决策/秒，"
    f"PPO {ppo['decisions']/e['python_wall']['ppo']:.2f} 决策/秒。"
    f"进程树 RSS 峰值 DAgger {dag['peak_tree_rss_mib']:.0f} MiB、PPO {ppo['peak_tree_rss_mib']:.0f} MiB。"
    f"WSL 在 Java 存活的 {res['samples_java']} 个采样点观察到 {res['max_wsl_used']:.0f} MiB 峰值、CPU 利用率中位 {res['median_wsl_cpu']:.1f}%，"
    f"观测并行 Java 数最高 {res['max_java']}。资源采样间隔 12 秒，从 DAgger 中段开始。",
    f"全项目累计真实 **DAgger {ledger['dagger_total']:,} 决策**、**PPO {ledger['ppo_total']:,} 决策／{ledger['ppo_natural_total']} 个环境结束回合**。"
    f"两类训练交互合计 {ledger['dagger_total']+ledger['ppo_total']:,} 决策，PPO 累计 {ledger['ppo_ticks_total']:,} 游戏刻。按已核对的 DAgger 环境结束回合合并计账时为 {ledger['ppo_natural_total']+ledger['dagger_known_ends']} 个结束回合，另列本轮 PPO 配额截断，并无通过重开目录重置预算。"
    f"DAgger 本轮 {dt['game_ticks']:,} 游戏刻，P3.1 可从轨迹核对 {ledger['dagger_known_p31_ticks']:,} 刻，P1 的 64 个 DAgger 决策缺少逐步刻数。"
    f"本轮非训练交互 {ledger['nontraining_steps']:,} 决策、{ledger['nontraining_ticks']:,} 刻、{ledger['nontraining_ends']} 个环境结束回合。未使用人工样本。{direct}",
    "",
    "源码修改集中于 `mc_rl/models.py`、`mc_rl/imitation.py`、`mc_rl/ppo.py`。三段真实运行及评估脚本在各自运行目录。"
    "全量单测 57 通过、1 项跳过，跳过项为课程可选自创任务。定向验证覆盖旧权重加载、水平动作概率、BC 标签过滤、PPO 样本 log-prob 与有效标签、`PolicyAgent` 加载与选择。"
    f"基线 Git 版本 `{(R/'git-base.txt').read_text().strip()}`，课程环境与任务文件的受保护 diff 为空，既有权重和数据的哈希逐项一致。"
    f"{link_to('本轮增量源码 diff','P3_2_CODE.diff')} {link_to('单元测试日志','unittest.log')} {link_to('历史产物哈希检查','immutable-check.log')}",
    "",
    f"完整实验产物位于 WSL 工程 `{link}/`。从 Windows 可访问 `\\\\wsl.localhost\\Ubuntu-22.04\\home\\lenovo\\projects\\Homework2-MC\\{link.replace('/',chr(92))}`。","")
output="\n".join(h)
(top/"P3_2_ANALYSIS.md").write_text(output,encoding="utf-8")
tail=f"""
## P3.2 · 跨地图 DAgger 与混合 PPO

同权重零效果动作掩码短测使水平回正从 {original['zero']} 次降为 {masked['zero']} 次，无效重复从 {original['repeated']*100:.1f}% 降为 {masked['repeated']*100:.1f}%，未增加两张诊断地图的技能里程碑。新掩码纳入本轮候选，训练与推理共用掩码。

本轮跨 6 张训练地图采集 {dt['decisions']} 步 DAgger，{dt['student_executed']} 步由学生执行，保留 {dag['retained_rows']} 条历史样本及 {dag['new_selected']} 条去重后的新标签。混合 PPO 用 3e-5 学习率，覆盖采木、合成、庇护，实际 {ppo['decisions']:,} 步、{ppo['updates']} 次策略更新、{ppo['natural_episodes']} 个环境结束回合。{effect_summary(marks['ppo'],marks['dagger'])}。开发选择 **{display(sel['selected'])}**，权重 `{primary}`。{go}

真实阶段用时 {e['python_wall_sum']/60:.2f} 分钟，课程累计真实 DAgger {ledger['dagger_total']:,} 决策，PPO {ledger['ppo_total']:,} 决策／{ledger['ppo_natural_total']} 个环境结束回合。单测 57 通过、1 个可选接口跳过。部署、历史权重与官方文件通过保护核验。详见 [P3_2_ANALYSIS.md](P3_2_ANALYSIS.md)，源码差异、配置、回放、阶段权重和审计数据保留于 `{link}/`。
"""
status=top/"PROJECT_STATUS.md"
original_doc=status.read_text(encoding="utf-8")
marker="\n## P3.2 · 跨地图 DAgger 与混合 PPO\n"
if marker in original_doc:
    original_doc=original_doc.split(marker,1)[0]
status.write_text(original_doc.rstrip()+"\n"+tail,encoding="utf-8")
