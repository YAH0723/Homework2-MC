# 教师实验文件 · 2026-12-14

[打开本仓库的完整实验包](https://github.com/YAH0723/Homework2-MC/releases/tag/teacher-nav-17-20261214) · [各包 SHA256](runs/day-nav-17/SHA256SUMS.txt) · [组员交接](TEAM_HANDOFF.md)

日常改代码只需拉取 main。要查上一局，直接在本地打开 [路线图](runs/day-nav-17/ROUTE_16.html) 或 [中文解说](runs/day-nav-16/NARRATED.html)。第 16 版的逐步日志、画面、回放和同源 64 / 128 配对文件随仓库提供。逐决策的原始 NPZ 和其余历史大文件见下表。

## 需要哪个包

各 ZIP 内保留从 runs/ 开始的原路径，可解压到独立目录。共 21 包，2,470,859,832 字节，54,479 个文件，其中 51,578 份逐步原始记录。含重复地图、失败局、开发局和长时间等待，不能将文件数当作已通过筛选的训练样本量。第 17 版本身只做了离线检查，全部文件在 [day-nav-17](runs/day-nav-17/)。

|内容|下载|
|---|---|
|第 16 版，86243 存活 23,987 刻|[day-nav-16.zip](https://github.com/YAH0723/Homework2-MC/releases/download/teacher-nav-17-20261214/day-nav-16.zip)|
|第 15 版，同图死亡样例与早期中断前缀|[day-nav-15-full.zip](https://github.com/YAH0723/Homework2-MC/releases/download/teacher-nav-17-20261214/day-nav-15-full.zip) 与 [day-nav-15.zip](https://github.com/YAH0723/Homework2-MC/releases/download/teacher-nav-17-20261214/day-nav-15.zip)|
|单版历史实验|day-nav-01 至 05、08 至 13 各一份同名 ZIP|
|第 6 版三图对照|day-nav-06-tools.zip 及 day-nav-06-86241、86242、86243 三份 ZIP 解压到同一空目录。完整三图查看器需要四份齐全。|
|第 7、14 版和过程记录|navigation-notes.zip 包含 day-nav-07、day-nav-14、day-nav-progress、movement-review-01|
|工作台与早期全天实验|teacher-table-01.zip、day-refine-01.zip|

未上传 Python 编译缓存、运行时 PID、安装环境和本机凭据。历史目录保留当时源码和输出，版本之间的特征、动作和回放字段会有差异。项目状态中旧的 HTML 链接需要对应 ZIP 的内容。

## 核验与离线重建

在仓库根目录执行。将需要的 ZIP 放在单独下载目录。以下命令核对第 16 版，使用新临时目录，不覆盖仓库保留的回放。无需启动游戏。

~~~bash
set -e
pack=day-nav-16.zip
downloads="$HOME/Downloads"
sums="$PWD/runs/day-nav-17/SHA256SUMS.txt"
(cd "$downloads" && grep -F "  $pack" "$sums" | sha256sum -c -)
work=$(mktemp -d)
python -m zipfile -e "$downloads/$pack" "$work"
export PYTHONPATH=. MC_RL_WALK_TURNS=1
python -m scripts.check_route3 "$work/runs/day-nav-16/run/paired"
mkdir "$work/rebuild"
cp -R "$work/runs/day-nav-16/run" "$work/rebuild/run"
bash scripts/run_day_teacher.sh --view "$work/rebuild"
~~~

查看输出的 NARRATED.html，与新的 viewer-frames/、run/ 保持相邻。重建入口用于当前协议的单局 survive_day。历史多局和旧动作协议请打开原包自带的查看器。不要把开发数据或正式评测轨迹并入训练。

## 本次工程记录

[导航补丁](runs/day-nav-17/changes.patch) · [离线站位复现](runs/day-nav-17/rim_check.py) · [河岸对照](runs/day-nav-17/water_check.py) · [测试](tests/test_teacher_inland.py)

~~~bash
export PYTHONPATH=. MC_RL_WALK_TURNS=1
python runs/day-nav-17/compare.py before rim_check.py
python runs/day-nav-17/compare.py after rim_check.py
python runs/day-nav-17/compare.py before water_check.py
python runs/day-nav-17/compare.py after water_check.py
~~~

站位取自真实 trace，坑和河岸使用合成地形。不能用这些结果替代一次新的完整实机验证。
