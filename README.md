# Minecraft 生存课程小组项目

本项目在课程仓库 v1.2.0 的基础上实现路线 3，包含 BC、DAgger 和带模仿损失的 PPO。首次接手时可从项目状态和 P3.3 结果开始。[项目状态](PROJECT_STATUS.md) · [P3.3 分析](P3_3_ANALYSIS.md) · [课程说明](Homework2-Minecraft.md)

## 本地启动

在 Linux x86_64 或 WSL2 的 Linux 家目录克隆仓库，按课程说明准备 Python 3.8 及依赖。运行真实 MineRL 时，从课程渠道获取对应 wheel。单元测试和 Mock 可先于真实环境安装运行。[课程安装说明](Homework2-Minecraft.md)

```bash
git clone https://github.com/YAH0723/Homework2-MC.git
cd Homework2-MC
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/mcrl.py --help
```

可用以下命令加载 P3.3 候选，检查 CPU 推理入口和默认提交入口。

```bash
python - <<'PY'
from mc_rl.models import load_checkpoint
from submission import agent

model, meta = load_checkpoint("runs/p3-3-1796575603611/dagger/bc.pt", device="cpu")
print("P3.3 candidate:", type(model).__name__)
print("Submission entry point:", type(agent).__name__)
PY
```

## 项目文件

| 内容 | 位置 |
|---|---|
| 训练入口、策略和环境封装 | [scripts/mcrl.py](scripts/mcrl.py)、[mc_rl](mc_rl/)、[survive_day](survive_day/) |
| 默认提交入口及其权重 | [submission.py](submission.py)、[weights/policy.pt](weights/policy.pt) |
| P3.3 综合 DAgger 候选 | [候选权重](runs/p3-3-1796575603611/dagger/bc.pt)、[聚合示范](runs/p3-3-1796575603611/dagger/aggregated.npz) |
| 训练、评估和候选选择依据 | [实验目录](runs/p3-3-1796575603611/)、[实验分析](P3_3_ANALYSIS.md) |
| 小组人工示范采集 | [人工采集指南](HUMAN_DEMO_GUIDE.md)、[启动器](scripts/start_human_capture.sh)、[采集窗口](scripts/collect_human.py)、[数据验收](scripts/check_human_demo.py) |

`runs/` 保留研究代码、训练数据、评估记录和代表性回放。部分历史脚本记录原开发机的绝对路径，复跑时需使用自己的环境路径与新实验目录。P3.3 独立实机记录截至 22,643 刻，结果的计时限制和回放情况见分析文档。[P3.3 分析](P3_3_ANALYSIS.md)

组员接受仓库邀请后即可使用上述地址克隆。提交修改时可以从 `main` 建立个人分支，推送后发起 Pull Request。
