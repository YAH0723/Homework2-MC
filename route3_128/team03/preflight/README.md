# 仅用于核对筛查方法

本目录保存本次资源预筛程序。采集者直接使用上级目录 batch03.sh，不需要预筛。scan.py 使用自然出生重置，只取出生时的观测。terrain.py 统计连通地表和任务资源，run.py 对每个未通过的槽位按原分工和数据用途补抽。资源门槛取自父包 gate_rules.py。没有按成绩改图。

如需在研究机独立复核，使用新的空目录复制这三个脚本、team03/draft.csv、父包 gate_rules.py 和 reserved.csv，另把父包第一批 screening.csv 复制为 previous.csv。设置 PYTHONPATH 指向父包 src 并激活课程环境，在该空目录运行 xvfb-run -a python run.py。这会实际启动 Minecraft 并耗时数小时。已有筛查结果见 team03/screening.csv。不在正式队列中运行或替换已发布的清单。
