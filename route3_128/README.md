# 路线三 · 128 画面与 33 个宏动作

## 当前交接已转到 V7

[模型、数据和实机复核入口](../route3_v7/README.md)。三批采集已经完成。以下为当时的采集与版本记录，复核 V7 请使用独立交接包，勿混用此目录的采集源码。

## 第三批 · A、B、C 每人 100 张自然出生新图

[下载第三批 ZIP](https://raw.githubusercontent.com/YAH0723/Homework2-MC/main/route3_128/team03/MC-Team03.zip) · [SHA256](https://raw.githubusercontent.com/YAH0723/Homework2-MC/main/route3_128/team03/MC-Team03.zip.sha256) · [操作与交回说明](team03/README.md) · [预筛结果](team03/PREFLIGHT.md) · [A](team03/A.csv) · [B](team03/B.csv) · [C](team03/C.csv)

第三批已通过资源预筛。使用独立新目录，解压后进入 `MC-Team03/team03`，只运行自己的一组，如 `bash batch03.sh B` 或 `bash batch03.sh C`。看板在 `results/组别/PROGRESS.html`。旧批次请保留在原目录。仅采教师示范，不训练，不按成败重跑。前两批未完成时先按原说明续采。下方为历史批次说明。

## 采集版 04 · B 组接着第 5 局跑

**已采完的局全部保留，包括任务未达标的完整记录。** 04 只补充已有火把时的进食计划文字。全天和入夜都使用这个修复。已完成整批的同学不要重跑。

[第一批下载与续采步骤](BATCH01.md) · [第一批 ZIP](https://raw.githubusercontent.com/YAH0723/Homework2-MC/main/route3_128/MC-Team01-run.zip) · [校验文件](MC-Team01-run.zip.sha256) · [90 局分工](schedule.csv)

B 组请保留整个 `MC-Team01-canopy03`。把新包解压到它旁边，在新目录 `MC-Team01-canopy04` 中执行 `bash resume-B.sh`。脚本先核验前 4 局，再从第 5 局 `survive_day / 458710851` 开头重采。找不到旧目录、局数不等于 4 或校验失败都会停止。**首次迁移不要直接执行普通启动命令。** 其他进度或目录名请看[接续说明](BATCH01.md)。

新采集快照 `2bd7a9b0ee8b`，保留局仍标 `c8bd282e2778`。分组、任务、地图、128×128、33 宏动作和重复 8 均不变。不要在含结果的旧目录原地覆盖工具。

## 第二批 · 同地图换任务与训练开局实验

**先完成各自的第一批。** 第二批用独立新目录，每人 30 局，前 4 局包含在内。训练图尝试换点，验证图自然出生。改点数据单列，未进入训练。请直接打开自己的任务卡看逐图分工、命令、复核重点和交回要求。

[第二批总说明](team02/README.md) · [A 本机](team02/A.md) · [B 组员一](team02/B.md) · [C 组员二](team02/C.md) · [下载第二批 ZIP](https://raw.githubusercontent.com/YAH0723/Homework2-MC/main/route3_128/team02/MC-Team02.zip) · [开局实测](team02/SMOKE.md)

## 以下为历史交接与单项开发说明

**[海岸复测、故障回放和组员实验存档](evidence/coast/README.md)** · 日常开发用 33 动作主线。两套不同动作协议的独立教师已移出 main，原始代码和实验记录见链接。

**历史资料与开发入口。** 本目录使用 04 版，包含课程 v1.2.0 的同版依赖源码和测试。十个任务有各自的教师，移动、瞄准、采矿、狩猎和防御共用部分实现。当前分工以顶部的 BATCH01.md 为准。

[新五图结果及回放](evidence/README.md) · [十项教师准备度](READINESS.md) · [源码树](src/mc_rl/teachers/) · [分工及训练预算](../TEAM_HANDOFF.md)

五张新图中有 4 局全天存活，但只有 1 局完成从采煤到封顶照明的完整过程。组员排查坑沿转向时可运行 `python route3_128/inspect_edge.py`，无需启动游戏。

## 在仓库根目录执行

使用已装好课程依赖的 Linux 或 WSL 环境，Python 3.8。实机需要课程提供的 MineRL wheel、Java 及 xvfb-run，按[作业环境说明](src/Homework2-Minecraft.md)配置。本目录没有重新分发安装包、运行时或模型权重。

```bash
git pull --ff-only origin main
python route3_128/verify.py
bash route3_128/runner/collect.sh --check wood 81001001 81001002
(cd route3_128/src && python -m pytest -q -rs)
```

以上步骤均不启动 Minecraft。verify.py 核对冻结源码、课程受保护文件、旧版 50 局表、当前已完成的逐步日志，并通过本目录的 BC 数据加载器读取 10 份示例。修改教师后候选校验值会不同，保留原始清单，用 Git 记录实验版本。

要实际运行，选定未占用的开发种子，去掉 --check。一条命令只做一个任务，按种子顺序在单环境运行。下方命令是两个独立例子，请按需选择。

```bash
bash route3_128/runner/collect.sh wood 81001001 81001002
bash route3_128/runner/collect.sh survive_day 81010001
```

任务名为 `explore wood craft tools hunt eat shelter torch nightfall survive_day`。脚本拒绝正式十图、同批重复种子和越界整数。历史开发图见[种子清单](evidence/history/development-seeds.csv)，该表覆盖以 route3-128 命名的批次。脚本不会跨机器自动去重。先约定各人的区间，验证集使用单独保留的地图。示例命令中的种子一旦用于演示就归开发集。

终端打印独立批次目录 `route3_128/runs/<任务>-<随机后缀>/` 和里程碑。想在本局完成后退出，可在该目录新建空文件 `STOP_AFTER_MAP`。每个 `demo/<任务>-<种子>/` 内有以下材料。

|文件|检查内容|
|---|---|
|REVIEW.html|本地浏览器打开，#step=数字 跳到决策步。含真实画面、状态、宏动作和库存|
|demo.npz|执行前 pov 形状为 N×128×128×3，vec 为 N×67，mask 为 N×33，labels 和 groups 均为 N|
|decisions.jsonl、actions.jsonl|逐步目标、执行结果、动作与时间刻。教师专属感知仅用于诊断|
|replays/teacher.npz|含终局画面的原始回放|
|summary.json、checked.json|游戏结果和一致性证据，死亡、失败也保留|

可用命令 `bash route3_128/runner/collect.sh --verify 单局目录` 只读复核。verified 表示数据和回放核对通过，valid 还要求满足该任务的目标和证据。即使 valid 为真，也要筛掉无效绕圈、压缩长时间等待。中断时即使有部分 NPZ 也不要混入正式数据。

## 版本与边界

- 实机参数固定为 128×128、33 动作、action_repeat=8。仅进食单项在本地设置饥饿 18、饱和度 0；自然开局单列。动作和任务定义分别见 [macros.py](src/mc_rl/macros.py) 和 [tasks.py](src/mc_rl/tasks.py)。
- [教师入口](src/mc_rl/teacher_route.py) 分派至 [十项调度](src/mc_rl/teachers/)。常用定位点有 [狩猎锁定](src/mc_rl/hunt_lock.py)、[普通脱困](src/mc_rl/navigation.py)、[坑沿与跳跃保护](src/mc_rl/day_safety.py)、[矿点换位](src/mc_rl/coal_access.py)、[石壁采掘](src/mc_rl/mining.py)、[选址](src/mc_rl/site_choice.py)。
- 仅由教师使用额外感知。学生需遵守官方受限接口。根目录保留旧版工具、学生模型和 P4 成绩，不能直接套用旧动作头、权重或其他尺寸的画面。运行脚本隔离了导入路径。测试和修改此版本请进入本目录的 src。
- 课程原版提交见 [course-commit.txt](course-commit.txt)。校验清单 [candidate.sha256](candidate.sha256) 和 [PROTECTED.sha256](PROTECTED.sha256) 对应本轮教师源文件与测试。受保护的 survive_day/、mc_rl/tasks.py 和评测规则保持不变。
- 旧版五图和相关实机证据仅供历史对照。04 沿用 03 的动作逻辑，三组通用入口已做离线预检及 A 组原片复核。不要把 190 行格式样例视作训练集或把教师存活率视作学生表现。
