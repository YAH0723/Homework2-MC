# H13e 生存智能体与十张地图回放

## 211 号定向复测成功案例

[查看时间点与物品变化](cases/211/README.md) · [四倍速录像](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-211-success/H13e-211-4x.mp4) · [播放器和日志包](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-211-success/H13e-211-case.zip)

同一局获得猪肉和煤，制作火把、封顶、照明并烤熟两块猪肉，存活 23,981 刻。此局从重复尝试中选出，未替换固定十图中的 211 号首轮结果。

## H13e 固定十图评测（含 11 号成功重试）

[查看存活时间和技能完成情况](evaluation/README.md) · [逐局原始 JSON](evaluation/raw/) · [汇总 JSON](evaluation/evaluation.json) · [技能 CSV](evaluation/skills.csv) · [下载评测包](01_H13e_evaluation.zip?raw=true)

11 号首轮死亡，本页仅收录成功重试。所选十局均存活全天，不能据此宣称首轮十图全胜。下方视频是另行选取的展示集。

## 关闭全部学习组件的十图消融

[消融结果与配置](ablation/README.md) · [NoLearn 原始 JSON](ablation/raw/) · [配对表](ablation/pairs.csv) · [下载消融结果包](02_NoLearn_ablation.zip?raw=true)

按每图首局配对，完整组和全关闭组均有 9 局存活全天。完整组沿用 11 号首次死亡记录，与上方展示用的重试口径分开。完整组 9 局剑镐齐备、6 局获肉，全关闭组分别为 1 局和 0 局。

## 训练过程

[训练方法、示范来源、网络结构和规模](training/README.md) · [下载 23 个训练材料文件](03_training.zip?raw=true) · [准确率曲线](training/curves/accuracy.png) · [交叉熵曲线](training/curves/loss.png)

H13e 沿用 H13d 的学习权重。我们用 DAPG24 的 30 局示范做监督模仿学习，另用 10 局验证。上层用 LightGBM 预测任务，下层用多层感知机预测采矿、庇护选址和竖井施工动作。保留已有的视觉与动作模型，并用规则检查动作合法性和安全性。

学习曲线根据原始数据与冻结参数复算。上层按树的轮次计算，下层按原随机种子复现训练，9 个网络的最终参数完全一致。查看[上层逐轮数据](training/curves/planner.csv)、[下层逐轮数据](training/curves/skills.csv)和[复算核验记录](training/curves/reproduction.json)。训练脚本依赖原工作区特征缓存，压缩包不含全量游戏示范。

## 推理与回放

[下载 H13e 推理包](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-showcase/H13e.zip) · [全部视频和播放器](https://github.com/YAH0723/Homework2-MC/releases/tag/h13e-showcase) · [推理源码和权重](agent/) · [逐局数据与 SHA-256](videos.json)

推荐先看 **211** 的采煤、火把和烤肉，再看 **307** 的追猎与拾取。点击下表种子可单独下载视频。将 [watch.html](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-showcase/watch.html) 和十个 MP4 按原文件名放在同一目录，用浏览器打开即可连播，点击事件按钮可跳到该动作前约两秒。

## 十段四倍速回放

这是从开发和复测中选出的展示集。7 段为 H13d 原始录像，149、307、401 为 H13e 复测。展示的十局均存活全天，6 局得到熟肉，1 局取得煤。这些数字只描述选中的录像，不能当作 H13e 单版本十图评测成绩或独立泛化结果。

| 种子与下载 | 来源 | 存活刻 | 生肉 | 熟肉 | 煤 | 观察重点 |
|---|---|---:|---:|---:|---:|---|
| [11 ↗](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-showcase/H13d-11-4x.mp4) | H13d 原始 | 23992 | 3 | 3 | 0 | 获得 3 块肉，庇护后烤熟。 |
| [23 ↗](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-showcase/H13d-23-4x.mp4) | H13d 原始 | 23999 | 0 | 0 | 0 | 未获得原木，直接观察无工具时的封顶保命。 |
| [47 ↗](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-showcase/H13d-47-4x.mp4) | H13d 原始 | 23990 | 1 | 1 | 0 | 获得 1 块肉，建好熔炉后烤熟。 |
| [83 ↗](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-showcase/H13d-83-4x.mp4) | H13d 原始 | 23985 | 0 | 0 | 0 | 圆石峰值达到 74，仍未取得煤。 |
| [149 ↗](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-showcase/H13e-149-4x.mp4) | H13e 第一轮 | 23945 | 0 | 0 | 0 | 保留第一轮存活录像。完成工具和庇护，未获肉。 |
| [211 ↗](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-showcase/H13d-211-4x.mp4) | H13d 原始 | 23994 | 2 | 2 | 1 | 取得煤并制作 4 支火把，同时烤熟 2 块肉。 |
| [307 ↗](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-showcase/H13e-307-4x.mp4) | H13e 第三轮 | 23999 | 2 | 2 | 0 | 第三轮成功拾取 2 块肉，封顶后烤熟。 |
| [401 ↗](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-showcase/H13e-401-4x.mp4) | H13e 第一轮 | 23999 | 2 | 2 | 0 | 本次取得 8 根原木，制成剑镐并烤熟 2 块肉。 |
| [503 ↗](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-showcase/H13d-503-4x.mp4) | H13d 原始 | 23991 | 0 | 0 | 0 | 圆石峰值 8，未取得肉和煤。 |
| [607 ↗](https://github.com/YAH0723/Homework2-MC/releases/download/h13e-showcase/H13d-607-4x.mp4) | H13d 原始 | 23982 | 2 | 2 | 0 | 取得 2 块肉，未取得煤，庇护后烤熟。 |

物品数取宏动作开始时记录的背包峰值。生肉和熟肉可能是同一批食物，不能相加。游戏按 20 刻每秒计，每 4 刻采一帧并以 20 fps 编码。右侧信息栏在录像时添加，智能体接收 128×128 画面。课程评测使用 action_repeat=1。

### 复测如何选取

- 307 前两轮存活但未取得肉，第三轮成功获肉并烤熟。四倍速约 00:37 首次出剑，00:59 获肉，02:25 封顶，02:38 获得熟肉。
- 149 选第一轮全天存活录像。第二轮曾获肉但被骷髅射杀，第三轮在采木时被蜘蛛击杀。
- 401 选第一次复测。该局取得了 8 根原木，无法用来证明 5 根原木的超时条件发挥了作用。

## 模型和规则如何分工

上层模型根据观测与历史选择采木、工具、探索、狩猎、采矿和庇护等任务。下层结合视觉检测、动作模型和技能控制器执行任务。采矿和庇护使用 H13 的混合控制，动作合法性、危险规避、脱困和部分合成流程仍有规则约束。可从 [任务调度](agent/h12/policy12.py)、[采矿与庇护](agent/h12/hybrid13.py) 和 [本轮调整](agent/h12/adjust.py) 查看具体实现。

H13e 沿用 H13d 权重。到第 7200 刻后，在安全且尚未持有过工具等条件下，采木、探索或制工具阶段已有至少 5 根原木时会优先制作工具。狩猎时增加近距离牛羊花纹复核，检测到连续三对交替俯仰动作时尝试改变观察角度。采矿和庇护沿用 H13d。本次没有补跑消融实验。

## 在课程环境中加载

使用仓库主线提交 <code>5d69ac7</code> 对应的课程环境。从仓库根目录运行以下 Python 代码可在 307 上复测。若直接下载推理包，将路径换成包含 submission.py 和 h12 的解压目录。复测时出生位置和路径可能发生变化。

~~~python
import sys
from pathlib import Path
sys.path.insert(0, str(Path("h13e/agent").resolve()))
from submission import agent
from survive_day import eval as ev
assert ev.agent_pov_size(agent) == (128, 128)
print(ev.evaluate(agent, seeds=[307], action_repeat=1))
~~~

H13e.zip 的 SHA-256 为 <code>265dc004760ff858eb0fdef22fb3c587483f9ab23b5421239dc728ddd381c5e8</code>。本目录仅提供推理所需文件、回放索引与说明。
