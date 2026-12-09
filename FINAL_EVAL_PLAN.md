# Homework2-MC 正式评测与交付计划

## 冻结评测对象

- 正式候选使用 `runs/p3-4-1796629944324/ppo/checkpoints/step-2048.pt`，SHA256 `0a50dd42398f7e3c3c42f5e5c878729a6595eb32d9f12cc9a6bf9d12d015fd34`。
- 创建独立打包目录，将候选复制到提交包的 `weights/policy.pt`，确保包内 `submission.py` 从相对路径加载该文件并以确定性策略运行。历史权重和实验依旧保存在各自目录。
- 记录候选、训练预算、源代码 Git 基线与当前有意修改内容。先核验包内权重哈希和一次 Mock 导入，再进入固定十种子阶段。[冻结候选依据](P3_4_ANALYSIS.md)

## 主策略的正式评测

正式评测只在本计划阶段一次性使用固定种子 `11, 23, 47, 83, 149, 211, 307, 401, 503, 607`。使用 v1.2.0、`survive_day`、64×64、确定性策略和 `action_repeat=1`。全部自然结束，单独记运行异常并按同一权重复跑该种子。结果不反馈给训练和候选选择。

在冻结后的独立评测目录执行下列入口。动作、状态、奖励处理和完成口径由课程接口控制。

```bash
mkdir -p results
xvfb-run -a python - <<'PY'
from submission import agent
from survive_day.eval import evaluate, write_report

report = evaluate(agent, action_repeat=1)
write_report(report, "results/policy.json")
PY
```

对照正式字段 `median_survival_steps`、`completed_day_count`、十种子逐局生命和饥饿值。死因用在评测进程旁记录的观测轨迹补齐。按官方规则使用 `survival_steps >= 23800` 且仍存活。独立受限接口的调查轨迹和公开基线由各自来源单独标注。

## 三基线与消融

| 项目 | 谁负责 | 合并前检查 |
|---|---|---|
| `noop.json`、`daytime.json`、`random_macro.json` | 已分配给组员 | 固定十种子、v1.2.0、64×64、`--action-repeat 1`、逐局结果与原始路径 |
| `policy.json` | 主模型正式评测 | 冻结哈希、一致的提交入口和官方接口 |
| 模仿与 PPO 阶段对照 | 评测阶段 | P3.4 DAgger 和入选 PPO 快照已存在。需要实机同协议对照时冻结二者，复用与主策略重合的结果 |
| 掩码和 Replay BC 消融 | 报告阶段 | P3.2 同权重掩码实验可引用，P3.3 固定 rollout 对照作为离线 Replay BC 证据 |

以现有实验和分工补齐结果文件，不把不同接口、种子或墙钟条件下的观测值直接混成一组分数。若需要额外跑一个真实消融，优先选择主策略与最接近的另一个已存在权重，不重启优化循环。

## 提交包核验

- 生成 `results/dashboard.html`，附至少一局完整回放 HTML。全天回放优先保留，同时另选能说明真实技能与失败原因的代表轨迹。
- 整理 `report.pdf` 与 `pre.pptx`。报告包含四策略十种子表、训练曲线与累计预算、已有消融的适用范围、学生独立技能和失败分析。
- 按课程要求制作由组长学号命名的 ZIP，顶层目录同名。`code/mc_rl/` 按发布包相对路径放改动源码，将其覆盖到一份干净发布包后核验入口和权重。包内保留四份 JSON、看板、`results/replay/` 和报告材料。临时检查点、数据集、Minecraft 客户端和缓存保存在实验机器上。
