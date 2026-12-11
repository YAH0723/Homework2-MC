# Minecraft 生存课程小组项目

**2026-12-11 组员请先读 [交接说明](TEAM_HANDOFF.md)。** 已同步最新规则教师、自动采集和配对导出工具。先处理重复回访，再补采进食和稳定照明。正式 P4 与三项公共基线见交接说明。

[44 局教师回放](TEACHER_EPISODES.md) · [路线 3 训练方案](ROUTE3_TRAINING_PLAN.md) · [采集与实测](ROUTE3_CAPTURE.md) · [正式结果](P4_EVALUATION.md) · [组员基线](results/public_baselines_ar1_4483053/BASELINE_REPORT.md)

## 本地启动

在 Linux x86_64 或 WSL2 的 Linux 家目录克隆仓库，按课程说明准备 Python 3.8 及依赖。运行真实 MineRL 时，从课程渠道获取对应 wheel。单元测试和 Mock 可先于真实环境安装运行。[课程安装说明](Homework2-Minecraft.md)

```bash
git clone https://github.com/YAH0723/Homework2-MC.git
cd Homework2-MC
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/mcrl.py --help
```

先运行 `python -m scripts.verify_handoff` 离线核对数据。下面仅演示历史 P3.3 和旧部署入口，正式模型请按交接说明加载。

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
| 自动教师与样本审核 | [采集](scripts/collect_route3.py)、[配对导出](scripts/export_route3.py)、[验收](scripts/check_route3.py)、[最新回放](runs/route3-daylight-01/QUALITY.html) |
| 小组人工示范采集 | [人工采集指南](HUMAN_DEMO_GUIDE.md)、[启动器](scripts/start_human_capture.sh)、[采集窗口](scripts/collect_human.py)、[数据验收](scripts/check_human_demo.py) |

`runs/` 保留研究代码、训练数据、评估记录和代表性回放。部分历史脚本记录原开发机的绝对路径，复跑时需使用自己的环境路径与新实验目录。P3.3 独立实机记录截至 22,643 刻，结果的计时限制和回放情况见分析文档。[P3.3 分析](P3_3_ANALYSIS.md)

组员接受仓库邀请后即可使用上述地址克隆。提交修改时可以从 `main` 建立个人分支，推送后发起 Pull Request。
