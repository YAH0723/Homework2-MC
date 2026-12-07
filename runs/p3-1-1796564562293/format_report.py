import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent.parent
d=json.loads((ROOT/"p31-evidence.json").read_text())
models={"old-bc":"原 BC","new-bc":"补样 BC","dagger":"DAgger","ppo":"混合 PPO"}
skills={"wood":"采木","craft":"合成","shelter":"庇护","eat":"进食"}
stats=d["selected"]["statistics"]
winner=d["selected"]["winner"]
best=stats[winner]
i=d["independent_summary"]
a=d["path_a"]
p=d["ppo"]
old=stats["old-bc"]
new=stats["new-bc"]
dag=stats["dagger"]
ppo=stats["ppo"]
report=(ROOT/"analysis-template.md").read_text()

def rank(s):
    return s["reached"],s["progressed"],s["score"],s["log"],-s["deaths"],-s["repeated_no_effect"]

def succinct(s):
    return f"{s['progressed']}/{s['tasks']} 有里程碑，{s['reached']}/{s['tasks']} 完成，共 {s['log']:g} 根原木"

def flags(x):
    details='、'.join(x["milestones"]) or '无'
    if x["died"]:
        details+=f"；死亡 {x['death_cause'] or '未知'}"
    return details.replace("；","，")

conclusion=(f"单轮真实混合学习已执行。开发评估选中 **{models[winner]}**，"
            f"{succinct(best)}。选定后在全新的地图上完成了 {i['attempts']} 次短测，"
            f"其中 {i['progressed']} 次出现里程碑，{i['reached']} 次完成任务。")
table=["| 模型 | 有里程碑 | 完成 | 总分 | 原木数 | 重复无效占比 | 零俯仰回正次数 | 死亡 |",
       "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
for who,s in stats.items():
    table.append(f"| {models[who]} | {s['progressed']}/{s['tasks']} | {s['reached']}/{s['tasks']} | {s['score']:g} | {s['log']:g} | {s['repeated_no_effect']:.1%} | {s['zero_level']} | {s['deaths']} |")
detail=["| 开发任务／地图 | 原 BC | 补样 BC | DAgger | 混合 PPO |",
        "| --- | --- | --- | --- | --- |"]
dev_attempts=d["development"]["attempts"]
for task,seed in d["selected"]["matched_cases"]:
    detail.append(f"| {skills[task]}／{seed} | "+" | ".join(flags(dev_attempts[f"{m}-{task}-{seed}"]) for m in models)+" |")
counts=d["selected"]["completed_by_model"]
detail.append("")
detail.append(f"以上覆盖 {len(d['selected']['matched_cases'])} 个完整匹配任务组。"
              f"闭环短测实际记录 {sum(counts.values())} 局，分模型明细包含出生点、采集数量、死亡原因和宏动作直方图。"
              f"[开发评估](runs/{ROOT.name}/dev/summary.json) · [锁定选择规则和排名](runs/{ROOT.name}/selection.json)")
it=["| 独立任务／地图 | 决策步数 | 实际里程碑 | 采集原木 | 重复无效占比 |",
    "| --- | ---: | --- | ---: | ---: |"]
for x in d["independent"]["attempts"].values():
    it.append(f"| {skills[x['task']]}／{x['seed']} | {x['decisions']} | {flags(x)} | {x['collected'].get('log',0):g} | {x['repeated_no_effect']/x['decisions']:.1%} |")
text_ind=(f"按完成数、进展次数、总分、采集数量、死亡和有效性顺序，只用开发结果选出 {models[winner]}。"
          +"随后用 1881–1884 复测该权重。\n\n"+"\n".join(it)
          +f"\n\n独立评估原木总量 {i['logs']:g}，完成 {i['reached']}/{i['attempts']}。"
          f"[独立短测记录](runs/{ROOT.name}/independent/summary.json)")
bc_action=", ".join(f"{k} {v}" for k,v in Counter(a["new_action_support"]).most_common(8))
raw_a=sum(x["raw"] for x in a["real_rule_teacher"].values())
new_a=sum(x["kept"] for x in a["real_rule_teacher"].values())
path_a=(f"真实教师补采保存 {raw_a} 个标签，筛出 {new_a} 条有结果或可关联到前方目标的片段。"
        f"再补入 P3.0 末尾较晚保存的 {a['postlocked_p3_food_rows']} 条，包括真实装备肉和进食。"
        f"共新增 {a['new_rows']} 条，累积 {a['combined_rows']} 条。"
        "筛选优先使用实际库存／里程碑变化、画面正前方射线的代理条件、有明确近程目标的调整和可观测卡住恢复。"
        f"主要新增标签为 {bc_action}。"
        f"[训练数据与动作分布](runs/{ROOT.name}/new-bc/result.json)")
episodes=", ".join(f"{k} {v}" for k,v in p["training_episode_count_by_task"].items())
ppo_info=(f"PPO 从本轮 DAgger 权重初始化，沿用原任务奖励和自适应课程，任务为采木、合成、庇护。"
          f"rollout 64、一次价值头预热，初始模仿系数 0.55，学习率 0.0001。"
          f"得到 **{p['decisions']} 个决策、{p['episodes']} 个环境结束回合、{p['actor_updates']} 次真实策略更新**。"
          f"结束回合分布为 {episodes}。有效教师标签占比 {p['bc_valid_range'][0]:.1%}–{p['bc_valid_range'][1]:.1%}，"
          f"模仿损失范围 {p['bc_loss_range'][0]:.3f}–{p['bc_loss_range'][1]:.3f}，"
          f"策略头参数变化 L2={p['actor_head_l2']:.4f}，所核验的损失与梯度有限。"
          "已结束回合只覆盖庇护和合成，短预算下没有可报告的采木训练回合。"
          f"[PPO 逐更新记录](runs/{ROOT.name}/ppo/metrics.jsonl)")
if rank(ppo)>rank(old):
    ppo_effect=f"相对原 BC，PPO 在开发对照的综合排序更高。PPO {succinct(ppo)}，原 BC {succinct(old)}。"
else:
    ppo_effect=f"PPO 在开发对照未超过原 BC。PPO {succinct(ppo)}，原 BC {succinct(old)}。"
if rank(ppo)>rank(dag):
    ppo_effect+=f"PPO 在本次开发排序高于 DAgger（{succinct(dag)}）。"
else:
    ppo_effect+=f"PPO 在本次开发排序未超过 DAgger（{succinct(dag)}）。"
bc_champion=max(("old-bc","new-bc"),key=lambda k:rank(stats[k]))
mixed_champion=max(("dagger","ppo"),key=lambda k:rank(stats[k]))
next_note=(f"{ppo_effect} 在两个训练分支中，{models[bc_champion]} 是 BC 分支最佳，{models[mixed_champion]} 是混合分支最佳。"
           f"当前优先保留 **{models[winner]}** 的权重 `{d['winner_weight']}`。"
           +("下一轮可以用该候选做进一步有界训练，并保留独立地图上的复现检查。"
             if i["progressed"]>=2 else
             "当前独立证据仍弱，下一轮优先用这份权重作训练和对照起点，重点复测采木以及连续庇护动作。"))
resource="、".join(f"{k} {v/60:.2f} 分钟" for k,v in d["phase_wall_seconds"].items())
offline=a["runtime_s"]+d["dagger"]["offline_recovery_fit_s"]
budget=(f"真实墙钟 **{d['total_real_seconds']/60:.2f} 分钟**，全流程 {d['all_real_decisions']:,} 个真实决策。"
        f"分段为 {resource}，另有约 {offline:.1f} 秒离线拟合。训练本轮计入 DAgger {sum(x['decisions'] for x in d['dagger']['segments'])} 步、PPO {p['decisions']} 步。"
        f"课程累计 DAgger {64+sum(x['decisions'] for x in d['dagger']['segments'])} 步，"
        f"PPO {128+p['decisions']} 步／{p['episodes']} 个结束回合。示范、开发与独立评估单列。"
        f"先前候选、旧筛选权重、原数据和部署权重通过逐文件哈希核对。"
        f"[整合证据](runs/{ROOT.name}/p31-evidence.json)")
replacement={"@CONCLUSION@":conclusion,"@PPO@":ppo_info,"@PATH_A@":path_a,"@DEV_TABLE@":"\n".join(table),
             "@DEV_DETAIL@":"\n".join(detail),"@INDEPENDENT@":text_ind,"@BUDGET@":budget,"@NEXT@":next_note}
for key,value in replacement.items():
    assert report.count(key)==1
    report=report.replace(key,value)
(BASE/"P3_1_ANALYSIS.md").write_text(report,encoding="utf8")
pstatus=BASE/"PROJECT_STATUS.md"
prior=pstatus.read_text().partition("\n## P3.1 · ")[0].rstrip()
status=f"""
## P3.1 · BC 与混合学习的真实效果对照

复现了水平视角反复回正。历史 50 步的网络排序与零效果执行一致。本轮实机捕获 54 步同类状态，完整动作掩码逐位不变，向量和图像持续变化，教师给出向下挖掘。执行纠正后观察到 dig1。384 步真实 DAgger 中有 321 步由学生执行。显式保留 469 条原示范，聚合为 853 条。PPO 从 DAgger 初始化，完成 {p['decisions']} 步、{p['episodes']} 个结束回合、{p['actor_updates']} 次策略更新。

补样 BC 新增 {a['new_rows']} 条示范片段，包含已验证的装备肉和进食样本。{conclusion} 推荐保留 `{d['winner_weight']}`。真实墙钟 {d['total_real_seconds']/60:.2f} 分钟。累计 DAgger 448 步，PPO {128+p['decisions']} 步／{p['episodes']} 个结束回合。正式权重哈希已核对。报告见 [P3_1_ANALYSIS.md](P3_1_ANALYSIS.md)，回放和训练记录在 `runs/{ROOT.name}/`。
"""
pstatus.write_text(prior+"\n"+status,encoding="utf8")
print(conclusion)
print(next_note)
print(budget)

