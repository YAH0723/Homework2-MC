import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
audit = json.loads((root/"real-audit.json").read_text())
attempts = audit["attempts"]
camp = json.loads((root/"candidate-confusion-summary.json").read_text())["raw"]
recap = "638/2643 · 24.14%"
assert camp["correct"] == 638
assert len(attempts) >= 17, f"real experiment still in progress: {list(attempts)}"
newest = {"tools":attempts["table-live-retest/tools-1202"],
          "eat":attempts["eat-followup/eat-1203"]}

def path_for(relative):
    return root/relative/"trace.jsonl"

def rows_for(relative):
    return [json.loads(x) for x in path_for(relative).read_text().splitlines()]

def details(relative):
    result = attempts[relative]["result"]
    trace = attempts[relative]["trace"]
    return result, trace

table_result = newest["tools"]["result"]
table_steps = rows_for("table-live-retest/tools-1202")
table_placements = [(x["decision"], x["tick"]) for x in table_steps
                   if x["executed"]=="place_table" and x["after"]["crafting_table"] < x["before"]["crafting_table"]]
table_pickup = next((x for x in table_steps if x["executed"]!="craft_table" and
                 x["after"]["crafting_table"] > x["before"]["crafting_table"]), None)
if table_result["repicked_table"] and table_pickup is not None:
    subsequent = [x for x in table_placements if x[0]>table_pickup["decision"]]
    if subsequent:
        b_fix = (f"控制复测 1202 中，实验脚本只负责砍落并靠近真实掉落的工作台。背包第 {table_pickup['decision']} 步 0→1，"
                 f"交还教师后第 {subsequent[0][0]} 步自主重放成功，记录了第二次 1→0。"
                 f"随后在 {table_result['decisions']} 步内"
                 + ("做出并装备工具，短任务通过。" if table_result["goal_met"]
                    else f"达成 {', '.join(table_result['milestones'])}，工具短任务仍未通过。"))
    else:
        b_fix = f"控制复测 1202 在第 {table_pickup['decision']} 步取回了工作台，但这次没有完成再次放置。"
else:
    b_fix = (f"控制复测 1202 共 {table_result['decisions']} 步，未同时形成工作台取回入包和重放的完整证据。"
             "重放分支当前只有定向回归支持。")
independent_table, _ = details("tools-live/tools-1411")
natural_table, _ = details("tools-live/eat-1241")
b_fix += (f" 首次控制复测只在原地砍落桌子，未走到掉落处，未触发取回分支。"
          f"新版自然回放 1241 的 eat 做了 {natural_table['decisions']} 步，里程碑 "
          f"{', '.join(natural_table['milestones']) or '无'}。独立种子 1411 的 tools "
          f"{independent_table['decisions']} 步，里程碑 {', '.join(independent_table['milestones']) or '无'}。")
hunt_result, hunt_trace = details("teacher-eat/hunt-1405")
b_fix += (" 种子 1405 的首次狩猎试验也出现相同的工作台砍回库存，发生于第 43 步，使用的是修正前的合成逻辑。"
          "这些样本均为诊断轨迹。")

eat_result, eat_audit = details("eat-followup/eat-1203")
eat_steps = rows_for("eat-followup/eat-1203")
last_eat = eat_steps[-1]["after"]
minimums = {k:min(x["native_food_fields"][k] for item in eat_steps for x in item["emitted"]
                  if k in x["native_food_fields"]) for k in ("food","saturation")}
ate_row = next((x for x in eat_steps if "ate" in x["newly"]),None)
meat_row = next((x for x in eat_steps if "meat1" in x["newly"]),None)
if ate_row and meat_row:
    c_fix = (f"最终复测 1203 共 {eat_result['decisions']} 步，先在第 {meat_row['decision']} 步真实拾肉，"
             f"第 {ate_row['decision']-1} 步装备 {ate_row['before']['hand']}，第 {ate_row['decision']} 步（{ate_row['tick']:,} 刻）达到 ate。该步食物 {ate_row['before']['food']:g}→{ate_row['after']['food']:g}，"
             f"肉类库存 {ate_row['before']['meat']:g}→{ate_row['after']['meat']:g}，"
             f"底层有 {sum(bool(x['keys'].get('use')) for x in ate_row['emitted'])} 次 use。"
             "这是一个诊断种子的完整实机进食结果。原始动作日志与回放保留，未当作新训练数据。")
else:
    c_fix = (f"最终复测 1203 共 {eat_result['decisions']} 步、{eat_result['survival_steps']:,} 刻，"
             f"{('第 %s 步再次拾肉' % meat_row['decision']) if meat_row else '未再次拾肉'}。"
             f"原生食物／饱和度最低 {minimums['food']:g}／{minimums['saturation']:g}，"
             f"结束时为 {last_eat['food']:g}／{last_eat['saturation']:g}，未观察到实际吃下。")
c_fix += (f" 独立种子 1405 的 hunt {hunt_result['decisions']} 步没有肉入包。"
          "其失败发生在工作台被取回后的工具准备阶段。")

duration_min = audit["round_seconds_total"]/60
raw_demo = audit["new_raw_demonstration_count"]
valid_demo = audit["demonstration_count_for_goal_reached"]
times = [x["result"]["decisions_per_s"] for x in attempts.values()]
cpu = sum(x["result"]["observed_cpu_core_seconds"] for x in attempts.values())
rates = (f"{min(times):.2f}–{max(times):.2f} 决策步／秒，中位数 {median(times):.2f}")
budget = (f"本轮 {audit['verified_attempts']} 次真实短测，共 {audit['real_decisions']:,} 个决策，"
          f"记录的环境阶段耗时合计 {duration_min:.2f} 分钟。"
          f"短测含重置，速度 {rates}。Python/JVM 进程树采样 RSS 峰值 "
          f"{audit['peak_process_tree_rss_mib']:,.1f} MiB，按各任务读到的进程 CPU 时间差累计约 {cpu:,.0f} 核秒，"
          "两项均为采样口径。计时细分见 [real-audit.json](runs/REPLACE_RUN/real-audit.json)。"
          f"保存了 {raw_demo} 条合法新标签作为原始诊断样本。其中独立 1403 庇护完成的 {valid_demo} 条"
          "为 2 次挖掘、1 次封顶和 46 次潜行停留，尚未加入训练，其余采木／合成短测未达到目标。"
          "本轮采样和训练均用 CPU，未耗尽 40 分钟／2,000 条工程上限。"
          "\n\n课程训练累计沿用此前记录。真实 DAgger 64 个决策，真实 PPO 128 个决策、2,048 游戏刻、0 完整局，"
          "均为 P1 用量，P2 与 P2.1 均未增加。离线 BC 与老师、学生诊断决策单列。"
          f"真实教师标签落盘量现至少为 P1 的 464、P2 的 2,643、P2.1 的 {raw_demo}，合计至少 {464+2643+raw_demo:,}；"
          "P1 的中断批按旧预算记录保守计数。课程策略上限仍按累计 100,000 决策或 100 局先到为准。"
          "本轮候选 72 次离线更新。真实累计墙钟参考 P1 约 8.16 分钟、P2 47.57 分钟，和本轮时间分别留档。").replace("REPLACE_RUN",root.name)
budget = budget.replace("；", "。")
print("TABLE",b_fix)
print("EAT",c_fix)
print("BUDGET",budget)

report = (root/"analysis-head.md").read_text() + (root/"analysis-tail.md").read_text()
report = report.replace("@CAND_RAW@",recap).replace("@TABLE_REAL@",b_fix).replace("@EAT_REAL@",c_fix).replace("@BUDGET@",budget)
folder_tip = "Windows 上可在资源管理器打开 `\\\\wsl.localhost\\Ubuntu-22.04\\home\\lenovo\\projects\\Homework2-MC` 查看实验产物和相对链接。"
report = report.replace("## 数据筛选", folder_tip + "\n\n## 数据筛选",1)
assert all(marker not in report for marker in ("@CAND_RAW@","@TABLE_REAL@","@EAT_REAL@","@BUDGET@"))
Path("P2_1_ANALYSIS.md").write_text(report)
status = Path("PROJECT_STATUS.md")
prior_status = status.read_text().partition("\n## P2.1 · ")[0].rstrip()
brief_b = "真实控制轨迹已验证取回后再次放置" if table_result["repicked_table"] and len(table_placements)>1 else "取回恢复通过定向回归，真实复测证据仍有限"
brief_c = "诊断种子完成真实进食" if ate_row else "真实复测有详细饥饿与饱和度证据，实际进食仍待验证"
entry = f"""## P2.1 · BC 动作坍塌与教师可靠性

V1 的 247 次历史真实前进全部由网络 argmax 发出，执行层无替换。对 2,643 条旧观测它仍全部预测前进。已逐张量复现保存的第 1 轮。筛选把训练前进比例推至 41.55%，验证仅为单种子的 20 条采木窗口，无稀有标签。第 1、2 轮验证均为 7/20，旧选轮规则保留第 1 轮。47 条真实小样本可拟合 10 类，参数和梯度验证通过。

原数据 2,643 条，经 1,785 条失败整轨迹、60 条窗口外记录、14 条反向转向和 1 条遮挡攻击排除，保留 783 条。受控候选离线训练观测预测 21 类，真实独立短测仍为 0/3，采木、合成转为重复砍伐。保留 V0、V1 与独立候选，提交权重哈希与既有记录一致。

教师的水域种子 1261 已上岸并完成庇护。查清工作台被砍回背包后仍使用旧位置，加入取回后重新放置，{brief_b}。进食修复疾跑卡住及避险反向覆盖，{brief_c}。`mc_rl/expert.py` 与 `mc_rl/imitation.py` 有改动，后者把空稀有验证桶显示为无数据。全量测试 57 通过、1 项可选测试跳过。

实际真实运行 {duration_min:.2f} 分钟，{audit['real_decisions']:,} 个诊断／候选评估决策，新增落盘 {raw_demo} 条原始诊断标签。进程树峰值 {audit['peak_process_tree_rss_mib']:,.1f} MiB。累计真实 DAgger 64 决策、PPO 128 决策／0 完整局。暂缓扩大 DAgger 与 PPO。完整证据见 [P2_1_ANALYSIS.md](P2_1_ANALYSIS.md)，日志、混淆矩阵、源码差异、权重与回放在 `runs/{root.name}/`。
"""
status.write_text(prior_status+"\n\n"+entry)

