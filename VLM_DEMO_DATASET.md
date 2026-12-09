# P5-R1-VLM · 数据集与质量审计

## 归档和训练资格

来源标为 `codex_vlm`，正式采用状态为 `pending_ta`。采样为真实 Minecraft、单实例、CPU、64×64、`action_repeat=8`。未加载任何策略做动作选择。种子 1204、1814、1261 都是非官方种子，也是便于匹配历史对照的世界，不能用这三张图证明新地图泛化。

| 轨迹编号 | 实际任务 | 种子 | 原始行 | 人工审阅候选 | 试验结果 |
|---|---|---:|---:|---:|---|
| wood-tools-1204-01 | survive_day | 1204 | 34 | 32 | A/B 成功，采 3 木并放台、制剑和制镐 |
| shelter-1814-01 | shelter | 1814 | 11 | 5 | C 封顶＋64 刻短等待成功，原任务长等待只完成前缀 |
| water-1261-01 | shelter | 1261 | 26 | 20 | D 成功上岸并重启挖掘。封顶净消耗证据不足，不计严格封顶 |
| 合计 | 2 种任务条件 | 3 | **71** | **57** | 真实环境与人工接口可用 |

每条原始目录都含 `demo.npz`、`steps.jsonl`、`episode.json`、全部放大 PNG 和完整回放。归档状态由环境任务进度另算，C/D 的 `partial_success` 表示没有采完原任务 `stay` 长等待，水域本身按独立端点记为成功。

## 格式和前后帧对齐

每个 NPZ 都有 `pov:uint8[N,64,64,3]`、`vec:float32[N,67]`、`mask:bool[N,33]`、`labels:int64[N]` 和 `groups:int64[N]`，groups 为实际 seed。掩码保存原学生合法字段，决策列表另外排除俯仰 0 时没有效果的 `look_level`。宏标签在动作执行前复制观察，执行后才写证明记录，全量检查了动作索引与宏名、合法性、请求 ID、种子、前置俯仰/时钟、PNG 还原到 RGB、相邻前后状态闭合、NPZ 图像与完整回放 `frames[:-1]` 的数组相等、末帧及回放 35／12／27 帧。原始三份和筛后合并文件均由原 `load_demos` 成功读回，无正式种子。原始哈希记录在质量 JSON 中。

原始文件：[A/B NPZ](runs/p5-r1-vlm-20261208/wood-tools-1204-01/demo.npz) · [C NPZ](runs/p5-r1-vlm-20261208/shelter-1814-01/demo.npz) · [D NPZ](runs/p5-r1-vlm-20261208/water-1261-01/demo.npz)。

完整操作：[A/B 日志](runs/p5-r1-vlm-20261208/wood-tools-1204-01/steps.jsonl) · [C 日志](runs/p5-r1-vlm-20261208/shelter-1814-01/steps.jsonl) · [D 日志](runs/p5-r1-vlm-20261208/water-1261-01/steps.jsonl)。

## 质量筛选

保留直接结果与带相邻证据的纠错上下文。A/B 原始第 1 步为时钟测试、第 9 步无库存结果，均从候选剔除，但保留原始记录。C 的 8 个相似安全蹲伏只留开始和末段，不把重复静止扩张成很多独立例子。D 保留深水起段、选取两个中段、到水面与岸上走动的连续段，以及下挖端点。D 不把侧边留缝的第二次封顶、不明净消耗的蹲守当成可靠 C 示范。筛后样本有间断，原始完整轨迹才是训练时序模型时应查阅的来源。

重要标签覆盖：`chop` 6、`craft_planks` 3、`craft_stick` 1、`craft_table` 1、`place_table` 1、`craft_sword` 1、`craft_pickaxe` 1、`dig_down` 3、`seal_above` 1、`sneak` 2。其余主要为迁移与姿态调整，按片段保留。技能成功与样本数量分开计算，单个动作出现一次不能说明学生会泛化。57 条是工程审核的候选行，**获准正式用于课程训练的新增行目前为 0**。

[候选 NPZ](runs/p5-r1-vlm-20261208/reviewed/candidate-demo.npz) · [逐行来源与筛选理由](runs/p5-r1-vlm-20261208/reviewed/provenance.jsonl) · [质量统计和规则对照](runs/p5-r1-vlm-20261208/reviewed/quality.json) · [审计脚本](runs/p5-r1-vlm-20261208/audit_vlm.py)。
