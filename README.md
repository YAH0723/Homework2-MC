# Minecraft 生存课程小组项目

## 路线三 V7 · 2026-12-24 最新交接

[组员从这里开始](route3_v7/README.md) · [权重、复核工具与同步回放](https://github.com/YAH0723/Homework2-MC/releases/tag/route3-v7-ft02-handoff) · [逐局结果](route3_v7/comparison.csv) · [三组数据入口](route3_v7/README.md#数据入口与下一步)

480 局原始示范已核验，V7 完成 BC、恢复微调和同权重三种动作选择对照。FT02 标准采样在一张开发图上满血生存 23,995 刻，90 分。尚未验证跨图稳定性，未更换正式策略。下方采集说明仅供追溯，不用按旧清单重采。

## 备选路线四 · R2 协作入口

[开发总方案与接口](ROUTE4_TEAM_PLAN.md) · [B 组员先做控制与上岸封顶](route4/B.md) · [C 组员先做数据与技能策略](route4/C.md) · [R0 / R1 / R2 消融验收](route4/EVAL.md)

路线三由组长独立推进。B、C 先按总方案检查 33 动作与 67 维原始输入，再并行开发。下方是历史采集资料，无需重新采集。这次发布的是计划和已验证的只读检查，R2 模型、实现与成绩待交付。

## 第三批 · A、B、C 每人 100 张自然出生新图

[下载第三批 ZIP](https://raw.githubusercontent.com/YAH0723/Homework2-MC/main/route3_128/team03/MC-Team03.zip) · [SHA256](https://raw.githubusercontent.com/YAH0723/Homework2-MC/main/route3_128/team03/MC-Team03.zip.sha256) · [操作与交回说明](route3_128/team03/README.md) · [预筛结果](route3_128/team03/PREFLIGHT.md) · [A](route3_128/team03/A.csv) · [B](route3_128/team03/B.csv) · [C](route3_128/team03/C.csv)

第三批已通过资源预筛。使用独立新目录，解压后进入 `MC-Team03/team03`，只运行自己的一组，如 `bash batch03.sh B` 或 `bash batch03.sh C`。看板在 `results/组别/PROGRESS.html`。旧批次请保留在原目录。仅采教师示范，不训练，不按成败重跑。前两批未完成时先按原说明续采。下方为历史批次说明。

## 采集版 04 · B 组接着第 5 局跑

**已采完的局全部保留，包括任务未达标的完整记录。** 04 只补充已有火把时的进食计划文字。全天和入夜都使用这个修复。已完成整批的同学不要重跑。

[第一批下载与续采步骤](route3_128/BATCH01.md) · [第一批 ZIP](https://raw.githubusercontent.com/YAH0723/Homework2-MC/main/route3_128/MC-Team01-run.zip) · [校验文件](route3_128/MC-Team01-run.zip.sha256) · [90 局分工](route3_128/schedule.csv)

B 组请保留整个 `MC-Team01-canopy03`。把新包解压到它旁边，在新目录 `MC-Team01-canopy04` 中执行 `bash resume-B.sh`。脚本先核验前 4 局，再从第 5 局 `survive_day / 458710851` 开头重采。找不到旧目录、局数不等于 4 或校验失败都会停止。**首次迁移不要直接执行普通启动命令。** 其他进度或目录名请看[接续说明](route3_128/BATCH01.md)。

新采集快照 `2bd7a9b0ee8b`，保留局仍标 `c8bd282e2778`。分组、任务、地图、128×128、33 宏动作和重复 8 均不变。不要在含结果的旧目录原地覆盖工具。

## 第二批 · 同地图换任务与训练开局实验

**先完成各自的第一批。** 第二批用独立新目录，每人 30 局，前 4 局包含在内。训练图尝试换点，验证图自然出生。改点数据单列，未进入训练。请直接打开自己的任务卡看逐图分工、命令、复核重点和交回要求。

[第二批总说明](route3_128/team02/README.md) · [A 本机](route3_128/team02/A.md) · [B 组员一](route3_128/team02/B.md) · [C 组员二](route3_128/team02/C.md) · [下载第二批 ZIP](https://raw.githubusercontent.com/YAH0723/Homework2-MC/main/route3_128/team02/MC-Team02.zip) · [开局实测](route3_128/team02/SMOKE.md)

## 以下为历史交接与单项开发说明

**2026-12-20 · 接手请先看 [路线三教师与采集入口](route3_128/README.md) 和 [小组分工](TEAM_HANDOFF.md)。** 当前开发版本使用十个独立教师、原生 128×128 和 33 个宏动作。拉取后先运行 `python route3_128/verify.py`，再按任务小批试采。仓库根目录仍保留此前的模型与工具。

[新五图结果及回放](route3_128/evidence/README.md) · [十项准备度](route3_128/READINESS.md) · [进度](PROJECT_STATUS.md) · [P4 正式评测](P4_EVALUATION.md)

## 历史教师与学生入口

以下根目录操作、脚本和模型属于前期版本。新采集统一使用上面的 route3_128 入口。

[第 16 版实际路线](runs/day-nav-17/ROUTE_16.html) · [完整中文解说](runs/day-nav-16/NARRATED.html) · [下载各版原始数据](TEACHER_ARCHIVES.md) · [全部进度](PROJECT_STATUS.md)

在已经配置好课程环境的 Linux 或 WSL 中，运行 `bash scripts/run_day_teacher.sh 86243` 可新开一局开发图，自动保留回放。只看旧回放请直接打开本地 HTML。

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
| 自动教师与样本审核 | [采集](scripts/collect_route3.py)、[配对导出](scripts/export_route3.py)、[验收](scripts/check_route3.py)、[最新回放](runs/day-nav-16/NARRATED.html) |
| 小组人工示范采集 | [人工采集指南](HUMAN_DEMO_GUIDE.md)、[启动器](scripts/start_human_capture.sh)、[采集窗口](scripts/collect_human.py)、[数据验收](scripts/check_human_demo.py) |

`runs/` 保留研究代码、训练数据、评估记录和代表性回放。部分历史脚本记录原开发机的绝对路径，复跑时需使用自己的环境路径与新实验目录。P3.3 独立实机记录截至 22,643 刻，结果的计时限制和回放情况见分析文档。[P3.3 分析](P3_3_ANALYSIS.md)

组员接受仓库邀请后即可使用上述地址克隆。提交修改时可以从 `main` 建立个人分支，推送后发起 Pull Request。
