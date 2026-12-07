import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
WORKSPACE=ROOT.parent.parent
e=json.loads((ROOT/"p3-evidence.json").read_text())
trace=json.loads((ROOT/"independent-trace-diagnostics.json").read_text())
gate=e["gate"]
roles={"whole":"旧筛选","fragments":"旧数据按片段","targeted-matched":"片段＋定向补样（等量）","targeted-full":"片段＋定向补样（全量）"}
skills={"wood":"采木","craft":"合成","tools":"工具","hunt":"狩猎","eat":"进食","shelter":"庇护",
        "table_recovery":"工作台恢复","water_escape":"水域脱困"}
bc_rows=["| 训练数据 | 独特样本 | 选中更新 | 训练损失（末 40 次） | 验证正确／分母 | 类别平均召回 | 选轮分数 |",
         "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
for variant,row in e["bc"].items():
    good=f"{round(row['acc']*row['val_n'])}/{row['val_n']}"
    bc_rows.append(f"| {roles[variant]} | {row['size']} | {row['update']} | {row['train_loss']:.4f} | {good} | {row['recall']:.2%} | {row['score']:.2%} |")
selected=e["bc"][e["bc_winner"]]
skill_rows=["| 全量候选验证技能 | 命中／动作分母 | 命中／直接结果动作分母 |",
            "| --- | ---: | ---: |"]
for label,value in selected["by_skill"].items():
    score=f"{value['hits']}/{value['n']}" if value["n"] else "无数据（0）"
    direct=f"{value['direct_hits']}/{value['direct_n']}" if value["direct_n"] else "无数据（0）"
    skill_rows.append(f"| {skills[label]} | {score} | {direct} |")
requested=(("wood",1821),("craft",1822),("shelter",1823),("wood",1824),("shelter",1825),("hunt",1826))
locked_rows=["| 技能／种子 | 旧筛选组 | 补样全量组 |",
             "| --- | --- | --- |"]
def trial(role,task,seed):
    x=trace.get(f"student-locked/{role}-{task}-{seed}")
    if x is None:
        return "未获得完整记录"
    marks="、".join(x["milestones"]) or "无里程碑"
    return (f"{x['decisions']} 步，{marks}；{x['distinct_actions']} 类，"
            f"{x['top_action']} {x['top_share']:.0%}") .replace("；","，")
for task,seed in requested:
    locked_rows.append(f"| {skills[task]}／{seed} | {trial('comparison',task,seed)} | {trial('selected',task,seed)} |")
samples=[row for key,row in trace.items() if key.startswith("student-locked/selected-")]
baseline=[row for key,row in trace.items() if key.startswith("student-locked/comparison-")]
positive=sum(bool(x["milestones"]) for x in samples)
fully=sum(bool(x["goal"]) for x in samples)
base_positive=sum(bool(x["milestones"]) for x in baseline)
base_full=sum(bool(x["goal"]) for x in baseline)
if gate["open_mixed"]:
    decision=f"补样全量候选在锁定的独立短测中，{positive}/{len(samples)} 出现实质里程碑，{fully}/{len(samples)} 完成短任务。重复技能达到门槛，触发有界混合试验。"
else:
    decision=(f"补样全量候选在独立短测中有 {positive}/{len(samples)} 项取得里程碑、{fully}/{len(samples)} 项完成。"
              "跨地图的可重复进展没有达到混合训练门槛。补样全量权重作为开发候选保留。")
reason=(f"两组真实对照中，旧筛选组 {base_positive}/{len(baseline)} 取得里程碑、{base_full}/{len(baseline)} 完成。"
        f"补样全量组 {positive}/{len(samples)} 取得里程碑、{fully}/{len(samples)} 完成。"
        "在 1821 的补样候选采木配对，起初有实际前进与转向，最远离起点约 7.41 格。随后第 26–75 步持续选择 look_level。"
        "此时俯仰已为 0，宏动作实际发送零相机增量和空按键，位置固定，采木库存为 0。"
        "这定位了该案例的闭环停滞：网络在水平姿态继续为视角回正给最高分。补样候选在部分地图有多类输出，仍可能在某类输入下陷入重复动作。"
        "1824 的候选第 32 步砍伐获得第一根原木，随后在采木任务中开始合成木板和木棍。"
    "1823 的庇护有 68/70 步视角回正、总位移为 0。1826 的狩猎有 66 次潜行，最终空气与生命降到 0。"
    "这些轨迹分别反映了无效动作重选、任务链偏离和入水后脱困不足。"
    "门槛要求同一技能在至少两个独立地图上重复出现里程碑，并在进展之前有不同动作及真实位移或朝向调整。")
if "ppo" in e and "dagger" in e:
    d=e["dagger"]; p=e["ppo"]; last=p["last"]
    mixed=(f"DAgger 单轮 {d['decisions']} 个真实决策，原始 {d['original_rows']} 条与新标签累积到 {d['combined_rows']} 条。"
           f"PPO 从 DAgger 初始化，{last['decision_steps']} 决策／{last['episodes']} 完整局，"
           f"{p['policy_updates']} 次策略更新，{p['value_only']} 次价值预热。持续模仿指标见 ppo/metrics.jsonl。")
    if any(name.startswith("mixed-compare/") for name in trace):
        comparison=[]
        for role in ("bc","dagger","ppo"):
            sub=[x for name,x in trace.items() if name.startswith("mixed-compare/"+role+"-")]
            comparison.append(f"{role} {sum(bool(x['milestones']) for x in sub)}/{len(sub)} 有里程碑，{sum(x['goal'] for x in sub)}/{len(sub)} 完成")
        mixed+=" 新地图对照为 "+"。".join(comparison)+"。"
elif "dagger" in e:
    d=e["dagger"]
    mixed=f"DAgger 实际采样 {d['decisions']} 决策，累计 {d['combined_rows']} 条。PPO 尚未获得任何完成更新。"
elif gate["open_mixed"]:
    mixed="独立技能门槛已通过，但本轮未获得完成的 DAgger 或 PPO 更新。启动器和阶段日志已保留。"
else:
    mixed="独立技能门槛未通过。DAgger 和 PPO 的实际用量均为 0，候选排序没有使用独立短测结果。"
dag=e.get("dagger",{}).get("decisions",0)
ppo=e.get("ppo",{}).get("last",{})
phase="、".join(f"{name} {v['seconds']/60:.2f} 分钟" for name,v in e["phases"].items())
wall=e["real_seconds"]/60
resource=(f"全部真实阶段累计 **{wall:.2f} 分钟**、**{e['real_decisions']:,} 个决策**。"
          f"单环境 Python/JVM 进程树采样峰值 {e['rss_peak_mib']:,.1f} MiB，短测含重置的速度中位数 "
          f"{e['trial_median_decisions_per_s']:.2f} 步/秒。分阶段为 {phase}。"
          f"课程真实策略训练继续累计为 DAgger {64+dag} 决策，PPO {128+ppo.get('decision_steps',0)} 决策／{ppo.get('episodes',0)} 完整局。"
          "示范和开发／独立评估分列。")
food_note="进食标签缺口仍待补充。"
food_path=ROOT/"food-final-labels.json"
if food_path.exists():
    food_metrics=json.loads(food_path.read_text())
    food_run=json.loads((ROOT/"food-final/eat-1203/result.json").read_text())
    actions=food_metrics["actions"]
    found=actions.get("eat",0)
    equip=actions.get("equip_meat",0)
    if found:
        rows=[json.loads(line) for line in (ROOT/"food-final/eat-1203/trace.jsonl").read_text().splitlines()]
        meal=next(r for r in rows if "ate" in r["newly"])
        food_note=(f"锁定短测完成后，最后一次进食补采改用保持短时航向的状态准备。"
                   f"第 {meal['decision']} 步记录实际进食，饥饿 {meal['before']['food']:g}→{meal['after']['food']:g}，"
                   f"肉 {meal['before']['meat']:g}→{meal['after']['meat']:g}。保存了 "
                   f"{food_metrics['rows']} 条筛选片段，其中 {equip} 条装备和 {found} 条进食，"
                   "与已锁定的 BC 训练集分开。")
    else:
        food_note=(f"锁定短测后，一次保持航向的进食补采进行了 {food_run['decisions']} 步。"
                   f"记录里程碑 {', '.join(food_run['milestones']) or '无'}，仍未获得真正进食样本。"
                   "该短测保留为定向诊断，BC 比较保持原有数据划分。")
report=(ROOT/"analysis-template.md").read_text()
for key,text in {
    "@DECISION@":decision,"@BC_TABLE@":"\n".join(bc_rows),"@TASK_TABLE@":"\n".join(skill_rows),
    "@LOCKED_TABLE@":"\n".join(locked_rows),"@FOOD_FOLLOWUP@":food_note,"@TRACE_FINDING@":reason,"@MIXED@":mixed,"@RESOURCE@":resource,
}.items():
    assert report.count(key)==1
    report=report.replace(key,text)
(WORKSPACE/"P3_0_ANALYSIS.md").write_text(report,encoding="utf8")
p=WORKSPACE/"PROJECT_STATUS.md"
prior=p.read_text().partition("\n## P3.0 · ")[0].rstrip()
status=f"""
## P3.0 · 定向示范与混合策略试训练

单环境规则教师新落盘 1,352 条训练候选标签，保留 249 条片段，覆盖采木、合成、工作台回收、水域脱困、庇护和拾肉。锁定的 BC 训练集仍缺真实装备肉和进食样本。{food_note} 人工采集说明已提供，正式使用等待助教许可。

同为 220 条时，补样片段组未超过旧筛选。使用全部 469 条的候选在 8 个独立开发地图、161 条验证记录上选轮分数 40.22%，类别平均召回 37.30%。候选 \`bc-targeted-full.pt\` 和旧筛选对照均已锁定。{decision} {mixed}

真实实验 {wall:.2f} 分钟、{e['real_decisions']:,} 决策。课程累计真实 DAgger {64+dag} 决策、PPO {128+ppo.get('decision_steps',0)} 决策。源码和部署权重完成保护核对。详见 [P3_0_ANALYSIS.md](P3_0_ANALYSIS.md) 和 [HUMAN_DEMO_GUIDE.md](HUMAN_DEMO_GUIDE.md)，日志及产物在 \`runs/{ROOT.name}/\`。
"""
p.write_text(prior+"\n"+status,encoding="utf8")
print(decision)
print(mixed)
print(resource)
