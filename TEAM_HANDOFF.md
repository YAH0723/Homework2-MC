# 小组交接 · 2026-12-11

**当前阶段是完善路线 3 的规则教师和筛选数据。** P4 正式评测与三项公共基线已经完成。最新教师在开发图上已通过推迟庇护的实机短测。优先减少工作台回访循环，并验证实际进食和持续照明，再扩大采集和做同源 64／128 BC 对照。详见 [路线 3 方案](ROUTE3_TRAINING_PLAN.md) 和 [采集实测](ROUTE3_CAPTURE.md)。

## 最新代码与证据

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
