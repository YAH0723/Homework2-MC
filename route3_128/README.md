> **第 1 批暂缓启动，正在复核出生点资源。** 请先不要使用旧版 64e15d714b6d 的队列或下载包。已启动的 B、C 组可在自己的 results/B 或 results/C 目录新建空文件 STOP_AFTER_MAP，本局结束后暂停。保留原片，等待本页的筛查结果和新清单。

# 路线三 · 128 画面与 33 个宏动作

## 第一批 90 局 · 三机采集

[操作说明与分工](BATCH01.md) · [直接下载采集包](https://github.com/YAH0723/Homework2-MC/raw/refs/heads/main/route3_128/MC-Team01-run.zip) · [校验值](MC-Team01-run.zip.sha256) · [全部种子](schedule.csv)

在课程 Linux 环境解压并进入 MC-Team01，或进入本次提交的 route3_128。每人只跑自己的命令。A 本机用 `bash batch01.sh A`，组员 B 用 `bash batch01.sh B`，组员 C 用 `bash batch01.sh C`。每人 30 张不同地图，原生 128×128，33 宏动作。打开 results/对应字母/PROGRESS.html 看实时进度和回放。批次结束后只回传自己组的原始结果给汇总人。后续 270 局尚未开采。

## 以下为历史交接与单项开发说明

**[海岸复测、故障回放和组员实验存档](evidence/coast/README.md)** · 日常开发用 33 动作主线。两套不同动作协议的独立教师已移出 main，原始代码和实验记录见链接。

**接手时从这里开始。** 本目录保存 2026-12-20 真实游戏所用的教师、课程 v1.2.0 的同版依赖源码和测试。十个任务有各自的教师，移动、瞄准、采矿、狩猎和防御共用部分实现。组员可直接分任务小批试采。先查动作质量和自然开局覆盖，再扩大采集。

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
- 本机五图使用相同教师及实机动作接口，组员入口去除了本机盘符和固定地图队列。便携入口已做离线预检、Mock、历史实机回放复核，尚未通过该新入口单独启动一轮真实游戏。不要把 190 行格式样例视作训练集或把教师存活率视作学生表现。
