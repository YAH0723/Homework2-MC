# 小组交接

## 2026-12-24 · 接手优先看这里

[路线三 V7 交接](route3_v7/README.md) · [下载模型与回放](https://github.com/YAH0723/Homework2-MC/releases/tag/route3-v7-ft02-handoff) · [路线四 R2 分工](ROUTE4_TEAM_PLAN.md)

- A 负责路线三。先复核 FT02 同图三种动作选择，下一步候选是标准采样多图生存验证。未启动新 DAgger 或 PPO。
- [B 负责控制与实机](route4/B.md)。打开回放包中 v7_decode01/SYNC.html，第 13 局重点看接近仙人掌、挖井和封顶后的等待。
- [C 负责数据与策略](route4/C.md)。看第 05、07、09、12 局，检查做出工具后如何切换技能、如何处理放置失败。保留训练验证划分，开发回放不进训练集。

三人各 160 局的原始教师数据已核验。下面为历史记录，采集、重跑和训练旧指令均不自动执行。

## 三机采集 · 树冠脱困版 03 · 第一批全量重采

[下载同版 ZIP](https://raw.githubusercontent.com/YAH0723/Homework2-MC/main/route3_128/MC-Team01-run.zip) · [B、C 组操作说明](route3_128/BATCH01.md) · [校验值](route3_128/MC-Team01-run.zip.sha256) · [90 局分工](route3_128/schedule.csv)

**A 组已启动。B、C 组各从第 1 局重跑 30 局。** 旧程序先在地图之间停下，保留旧目录。把新包单独解压，进入 `MC-Team01-canopy03`，在已配置好的课程 Linux 或 WSL 终端运行自己的一条命令。

|组别|启动|实时进度和回放|
|---|---|---|
|B 组员一|`bash batch01.sh B`|`results/B/PROGRESS.html`|
|C 组员二|`bash batch01.sh C`|`results/C/PROGRESS.html`|

三组共享快照前缀 **`c8bd282e2778`**。只保留本批新版作为训练候选。不要导入旧结果，不启动训练或后续批次。

## 以下为历史交接与单项开发说明

**[海岸复测、故障回放和组员实验存档](route3_128/evidence/coast/README.md)** · 日常开发用 33 动作主线。两套不同动作协议的独立教师已移出 main，原始代码和实验记录见链接。

**开发主线在 [route3_128/](route3_128/README.md)。** 从 main 拉取后先核对数据，再选一个方向接手。新入口已和根目录旧教师、学生权重隔离。

[十项任务证据](route3_128/READINESS.md) · [五张新地图、日志与回放](route3_128/evidence/README.md) · [已用开发种子](route3_128/evidence/history/development-seeds.csv)

**优先复现 42891804。** 在仓库根目录运行 `python route3_128/inspect_edge.py`，用第 1158 步的真实网格检查 24 个方向。当前代码没有放行任何平地出口。请将该例与第一局的普通脱困分开修复。第五局 46788173 可作封顶和照明的正例。

|建议分工|接手内容|验收证据|
|---|---|---|
|移动与安全|复现 51448346 的普通脱困左右摆动，检查 44416097 跌落前的连续前进|保留失败片段，比较同版本新图上的最久原地转向、位移、跌落和伤害|
|教师与采集|优先补采木、狩猎、真实进食和火把，少量复核探索、合成、工具和庇护|不同地图上的库存变化、放置和吃下事件。进食单项的特殊开局单列|
|筛选与 BC|先用十任务 NPZ 片段核对接口，按地图分训练和验证，原样保留原始数据|每类有效动作及覆盖地图、验证集分母、剔除无效循环前后的统计。未经验证不要整局混训|
|综合与评估|用 nightfall 和 survive_day 验证技能衔接，查看封顶、照明和实际生存|教师、学生、正式评测结果分开。十个正式种子仅用于正式评测|

**训练预算**　12 月 15 日后本机累计 DAgger 5,040 步、PPO 24,498 步，共 29,538 步，至少 474,080 个训练刻。56 个结束回合，96 次有动作开局，另有 2 次无动作自动重置。保守按 98 次开局记录。请统一组内账本并核实课程回合口径之后再安排在线训练。本次仅采教师，不增加学生训练步数。

**保留成绩**　P4 冻结模型的十图正式结果为全天 2/10。12 月 15 日另一次 64 画面重训在独立图 99622 存活 23,999 刻，但第 216 刻后无水平位移，未采木或封顶，未替换正式模型。组员已完成三基线。教师成绩不能计入学生成绩。

## 旧交接记录（以下为历史版本）

# 小组交接 · 2026-12-14

**主线是从出生到天亮的路线 3 规则教师。** 最新源码是第 17 版，实机回放截至第 16 版。先复测导航和庇护，再决定是否扩大采集。这里的生存成绩来自规则教师。学生正式评测仍为 P4 十图 2/10，三个基线已由组员完成。没有新增学生训练。

[实际路线与朝向](runs/day-nav-17/ROUTE_16.html) · [中文回放](runs/day-nav-16/NARRATED.html) · [实测记录](runs/day-nav-16/REAL_RUN.md) · [第 17 版修改](runs/day-nav-17/changes.patch) · [21 份实验包与下载说明](TEACHER_ARCHIVES.md) · [完整进度](PROJECT_STATUS.md)

克隆后在本地打开 HTML。路线图上北下南，可按顺序选择改向、入水和换址片段，跳到原画面。源码页只能查看 HTML 文本。完整回放需要保留相邻 viewer-frames 和 run 目录。

## 接下来先做什么

1. 用当前代码复测开发地图 86243，保持单环境、原生 128×128、动作重复 8。第 16 版采到原木 20 根，制作并收回工作台，做出两种工具，拾取 1 块羊肉，确认屋顶后活到 23,987 刻。重点看 8,032 刻附近入水和 10,152、11,016 刻两次换址连转。新路线可能在别处触发相同问题，按实际事件比较。出生点也可能不同。
2. 核对第 17 版靠岸择路、坑沿支撑检查在真实环境是否有效。新日志包含 water_distance、bank_reselect、step_off_rim 和 support。地形按可见范围过滤，不能用原始传感器中存在的物体推断教师已经看到。观察水边仍有无安全路线、转向后是否真的走出、是否掉进旧坑、屋顶和侧墙是否有效。再用 86241 / 86242 复查，三张都是开发图。
3. 后续看搜煤改向、真实进食和照明。第 16 版没有采煤或进食，封顶不等于照明成功。优先保留成功的局部技能和失败后的恢复动作，等待段单独标记。历史数据中高频转身、等待、采集空挥均需要筛选。先分清训练和开发用途，再做同源 64 / 128 对照。
4. 组员的 [teacher-20261213](https://github.com/YAH0723/Homework2-MC/tree/teacher-20261213) 仍是独立的采木实验，这次没有把它或其他 47 动作分支合进全天主线。请各自在最新 main 上开分支提交 PR，附上代码版本、种子、出生坐标、日志和复测结果。

## 组员快速启动

使用完整的 Linux / WSL 克隆和已有课程 Python 3.8 环境。需要安装时先看[课程说明](Homework2-Minecraft.md)。进入仓库根目录，先做离线检查。

~~~bash
git pull --ff-only
export PYTHONPATH=. MC_RL_WALK_TURNS=1
python -m unittest discover -s tests -v
python -m scripts.verify_handoff
python -m scripts.check_route3 runs/day-nav-16/run/paired
python runs/day-nav-16/verify.py
~~~

验收参考为 179 项通过、1 项可选扩展跳过。第 16 版开发集 2,666 行全部通过配对校验。核对工作台位置时，输入来自自身放置动作和标准状态估计。TeacherSight、Navigator 与 Expert 只做教师决策。

下面这条命令会启动真实 Minecraft，使用已有 Java 8、MineRL 和 Xvfb 环境。只运行一名规则教师，不训练学生。脚本每次创建全新目录，结束后输出中文回放路径。

~~~bash
bash scripts/run_day_teacher.sh 86243
~~~

可选离线重建方式见[数据包说明](TEACHER_ARCHIVES.md)。启动器已经在第 16 版完整原始文件副本上跑通离线回放生成。第 17 版的真实启动、走位和技能结果仍需验证。历史运行目录中的 launch.sh、build.sh 保留原机器路径和当时配置，复跑请用根目录下的新脚本。

## 动作协议与入口

|用途|约定|
|---|---|
|全天教师采集|启动 Python 前设 MC_RL_WALK_TURNS=1，使用 48 动作、71 维向量。默认不设时为 46 动作。|
|动作编号|0–32 是历史核心，33–44 是人工控制扩展，45 为空手，46、47 分别为边走边左转、右转 30°。其他分支 47 类编码不能拼接。|
|历史模型|P4 固定在 33 动作、67 维和冻结源码。复现用 P4 的 frozen 快照，避免把今天的教师或动作掩码混入正式结果。|
|教师与训练|[全天日程](mc_rl/expert.py) · [有限视野](mc_rl/teacher_sight.py) · [导航](mc_rl/teacher_navigation.py) · [采集](scripts/collect_route3.py) · [导出](scripts/export_route3.py) · [采集契约](ROUTE3_CAPTURE.md) · [训练计划](ROUTE3_TRAINING_PLAN.md)|

## 12 月 11 日交接存档

以下段落按当时版本保留，包含历史脚本、旧动作空间、P4 与基线结果。新采集以本文上半部分为准。

**当前阶段是完善路线 3 的规则教师和筛选数据。** P4 正式评测与三项公共基线已经完成。最新教师在开发图上已通过推迟庇护的实机短测。优先减少工作台回访循环，并验证实际进食和持续照明，再扩大采集和做同源 64／128 BC 对照。详见 [路线 3 方案](ROUTE3_TRAINING_PLAN.md) 和 [采集实测](ROUTE3_CAPTURE.md)。

## 当时的代码与证据

- 自动采集、配对导出、数据校验分别用 [collect_route3.py](scripts/collect_route3.py)、[export_route3.py](scripts/export_route3.py)、[check_route3.py](scripts/check_route3.py)。教师规则见 [expert.py](mc_rl/expert.py)。以原生 128 采集，导出同源 64。课程路线的 33 类应通过 load_demos(paths, action_count=33) 显式加载。人工工具继续支持 45 类。
- [短采与 66 条初筛样本](runs/route3-native-01/QUALITY.html)覆盖多类技能，但样本集中、缺转向与进食。原始合法池和初筛清单分开。
- [基准全天局](runs/route3-day-01/QUALITY.html)自然结束于 23999 刻，包含采木、工具、拾肉、封顶与长时间蹲伏。[全天模板两局](runs/route3-chain-01/QUALITY.html)均在开发图 85236 自然活到至少 23800 刻。其中一局做出 4 支火把，实际放置后回包，光照为 0。后续放置瞄准与持续光照检查已改过，尚待真机触发确认。
- [最新时序复测](runs/route3-daylight-01/QUALITY.html#tick=9176)在 9000 刻开始准备庇护，9016 刻下挖，9176 刻封顶，11824 刻按短测上限结束。拿到 3 份肉，封顶后光照仍为 0，另有 640 步在返回工作台。此局可复核时序，仍需筛选重复行为。
- 试采、全天和时序目录均含清单、代码快照、前后状态、日志与配对数据。GitHub 源码页显示 HTML 源文件。克隆后本地打开 QUALITY.html，保留相邻的 viewer-frames 文件夹。完成局的 paired 目录含可直接检查的 NPZ。开发份额与训练份额按各局 job.json 区分。中断局保留失败前缀。

## 本地验收与复跑

从完整克隆的 Linux 或 WSL 仓库根目录激活课程环境。第一次先运行离线检查。

~~~bash
git pull --ff-only
python -m unittest discover -s tests -v
python -m scripts.verify_handoff
python -m scripts.check_route3 runs/route3-daylight-01/attempt-1/paired
~~~

当前代码全量单测 76 项，75 通过、1 项可选自创任务跳过。最新 1260 条复测已通过 64／128 逐行配对与前向检查。

原始逐动作 NPZ 以每局的 raw-observations.tar.gz 保留。查看回放和使用配对数据可直接进行。重建查看器、重新导出、审计动作前原始输入时，在相应局目录解压。四个实验目录各有校验文件。

~~~bash
run=runs/route3-daylight-01
(cd "$run" && sha256sum -c raw-observations.sha256)
ep="$run/attempt-1/000-survive_day-85236"
tar -xzf "$ep/raw-observations.tar.gz" -C "$ep"
python "$run/quality_view.py" "$run"
~~~

新采集请先登记地图用途、选一个未使用的非正式种子，在新目录保存 JSON 清单。下例复现已有短测协议，仍属于同一开发地图。用项目说明中的 Java 8 和 MineRL 环境。正式十种子仅用于最终评测。

~~~bash
run="runs/route3-recheck-$(date +%s)"
xvfb-run -a python -m scripts.collect_route3   --jobs runs/route3-daylight-01/jobs.json --out "$run" --limit 1260
python -m scripts.check_route3 "$run/paired"
~~~

[世界用途登记](runs/route3-worlds.jsonl)含这批已使用地图。在新机器上也要合并其他历史实验和组员登记，避免训练、开发、独立验证重叠。[人工工具指南](HUMAN_DEMO_GUIDE.md)与[VLM 审计说明](VLM_DEMO_DATASET.md)可用于可选数据源。历史公开数据调查只同步报告、探针与转换工具，按来源获取外部样本。

## 已经取得的结果

同一官方十种子、真实 Minecraft、64×64、action_repeat=1。全天要求至少 23800 刻且仍存活。

|策略|中位存活刻|全天|
|---|---:|---:|
|noop|20795|3/10|
|daytime|16530|1/10|
|random_macro|19438|3/10|
|P4 混合策略|18544.5|2/10|

P4 平均 17434.6 刻。独立地图 2141 已跑通全天；正式结果的中位数和全天局数都只超过 daytime。不能宣称优于全部基线。正式回放确认部分采木、木板和木棍，完整工具、进食和主动庇护链仍缺证据。死亡原因是日志推断。十局样本有限，不能把开发结果当独立验证。

- [正式报告](P4_EVALUATION.md) · [官方原始 JSON](runs/p4-final-1796635720000/results/policy.json) · [逐局统计](runs/p4-final-1796635720000/statistics/seed_statistics.csv) · [三基线报告和原始文件](results/public_baselines_ar1_4483053/BASELINE_REPORT.md)
- [P3.4 训练与独立验证](P3_4_ANALYSIS.md) · [消融边界](ABLATION_SUMMARY.md) · [模型继承](CURRENT_MODEL_AUDIT.md) · [数据审计](TRAINING_DATA_AUDIT.md) · [性能诊断](PERFORMANCE_DIAGNOSIS.md)
- 上述历史报告、旧计划及草稿看板保留当时状态。里面“等待基线”等字样已经过时。提交前需汇总四份结果、更新看板，完成消融说明、报告、展示和打包，按课程要求由学生审核。

## 先认准文件

|用途|位置和注意事项|
|---|---|
|正式 P4|[step-2048.pt](runs/p3-4-1796629944324/ppo/checkpoints/step-2048.pt)，470850 参数，64 RGB、67 维状态、33 动作，水平回正掩码，确定性推理|
|原评测推理快照|[frozen](runs/p4-final-1796635720000/frozen/)，包含对应 submission.py、依赖源码和同一权重。在这个目录启动新的 Python 进程，避免导入根目录旧部署|
|继续研究|[P3.4 DAgger 权重](runs/p3-4-1796629944324/dagger/bc.pt) · [2840 行聚合](runs/p3-4-1796629944324/dagger/aggregated.npz) · [PPO 曲线](runs/p3-4-1796629944324/ppo/metrics.jsonl)。选中第 2048 步，整轮跑了 2304 步|
|当前开发代码|根目录动作表已扩到 45 类，旧编号不变。根目录 weights/policy.pt 是旧权重。不要直接用根目录 submission.py 声称复现 P4。训练旧权重时按需 upgrade=True，冻结复现不升级|
|历史教师数据|[按任务浏览 44 局](TEACHER_EPISODES.md)。原始回合和聚合训练行不能相加。训练要读动作前观测及标签，回放可能跳帧|
|可选采集|[键盘工具](HUMAN_DEMO_GUIDE.md) · [VLM 可行性](VLM_TEACHER_ANALYSIS.md)。人工、VLM、辅助脚本、工程测试分别标来源并隔离，人工及 VLM 正式使用待许可。禁止直接扫描全部 NPZ 混训|

P4 SHA256 为 `0a50dd42398f7e3c3c42f5e5c878729a6595eb32d9f12cc9a6bf9d12d015fd34`。在完整克隆的 Linux/WSL 仓库根目录激活课程环境后执行以下离线检查，无需启动 Minecraft。

~~~bash
git pull --ff-only
git switch -c team/skill-segments
python -m scripts.verify_handoff
(cd runs/p4-final-1796635720000/frozen && sha256sum -c ../frozen-files.sha256 && python -c 'from submission import model; print(model.config())')
~~~

分支名换成自己的。历史脚本可能引用原开发机路径及未随仓库提供的本地缓存，运行前核对输入和输出。当前同步为关键证据与推理快照，未上传整台机器的中间产物、个人操作记录或课程安装包。历史 diff 按原字节保留。

## 主要瓶颈

1. **技能覆盖不足。** 主链初始 BC 469 行，四轮 DAgger 后共 2840 行、27 张图，移动转向约 76.6%。综合任务仅 2 条主动封顶，主链没有实际进食标签。45 类中新增的 12 类也没有历史正样本。优先看独立成功地图数。
2. **教师和学生看到的信息不同。** 规则教师根据附近方块、实体和准星等特权信息选动作，学生只有标准画面与状态。隐藏目标引发的转向可能无法模仿。合法标签不保证有效，任务失败也可能有正确片段。
3. **反复无进展。** 单帧模型没有完整动作结果历史。早期 PPO 有技能退化，P4 入选的 2048 步只覆盖一张训练地图。尚不能断定扩大 PPO 会改善。
4. **分辨率结论未定。** [337 步配对试验](runs/resolution-pilot-1796723062798/RESOLUTION_PILOT.md)未证明 128 稳定胜过 64。旧 64 帧放大无法增加细节。先控制数据质量与训练量，再评估记忆和动作组合。

## 建议分工和验收顺序

|工作包|接手任务|验收|
|---|---|---|
|A 教师|给工作台回访设进展检查与恢复，保住 9000 刻庇护窗口|复现 85236 的重复回访。新分支须表现为位移、制工具或离开失败目标，单纯减少尝试数不算技能提升|
|B 数据和回放|复核进食、火把、采木恢复片段。保留失败局的有效局部动作|记录肉减少且饥饿恢复、火把库存持续下降且光照上升。封顶后长时间蹲伏可限权，原始数据全部保留|
|C 学习与验证|按整图分训练与验证，从同源 64／128 小试起步|固定 33 类、样本、初始化及更新数，报告逐类分母和真实地下／地面技能|
|D 交付|维护训练台账和 P4 复现，汇总基线、消融与失败证据|核对现有结果和冻结哈希，公开实验条件、未完成技能及标准复现命令|

四个历史切片回归样例可在 [教师历史回放](TEACHER_EPISODES.md)中定位。1802 合成要保留第 26–31 步与上游采木的衔接。1204 庇护第 3 步未成、第 4 步封顶。1241 仍有重复合成失败。1203 第 288 步进食有肉 2→1、饥饿 19→20，但该轨迹含脚本辅助。

## 共用约束

- 不改官方环境、mc_rl/tasks.py 或评分规则。正式种子 11、23、47、83、149、211、307、401、503、607 仅用于正式报告。训练、开发、最终独立验证按世界隔离，同局所有衍生数据同组。
- 截至 P4 已记 DAgger 3552、PPO 8064，共 11616 个训练决策、25 个环境结束回合。限额为全组累计 10 万决策或 100 局，先到为准。开跑前统一对账中断、启动局及之后的记录，指定一人分配额度。教师采集、评估、离线更新另记。不要按个人或目录重置。
- 单机先单环境 CPU。每项实验用新目录，记录 Git 提交、配置、种子、来源、权重哈希、真实日志和失败案例。每人单独分支发 PR，附测试命令和结果。未经共同确认不覆盖部署权重、不重跑正式十种子。
