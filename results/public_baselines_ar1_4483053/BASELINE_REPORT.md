# 三个公共基线实验报告

状态：30/30真实游戏局已正常结束并通过校验。

## 配置与源码

- 仓库：https://github.com/YAH0723/Homework2-MC
- 提交：`4483053e289172e24d44cd0b036e087dd7582ebb`
- 任务：survive_day；64×64；action_repeat=1；每次1个Minecraft实例。
- 固定种子：11、23、47、83、149、211、307、401、503、607。
- 未启用额外避险，未修改课程环境、任务或动作掩码。
- JSON按逐局原版eval输出、用课程原版summarize汇总。

## 三基线对比

|基线|中位存活刻数|完成一天|成功率|游戏评测墙钟秒数|
|---|---:|---:|---:|---:|
|noop|20795.0|3/10|30%|2651.2|
|daytime|16530.0|1/10|10%|2266.4|
|random_macro|19438.0|3/10|30%|1914.1|

![基线对比](baseline_comparison.png)

## 逐种子结果

|基线|种子|存活刻数|全天完成|最终生命|最终饥饿|死因|
|---|---:|---:|---|---:|---:|---|
|noop|11|16817|False|0.0|20.0|night_monster|
|noop|23|23994|True|18.333332|19.0|无死亡分类|
|noop|47|14596|False|0.0|17.0|night_monster|
|noop|83|20930|False|0.0|17.0|night_monster|
|noop|149|23999|True|20.0|20.0|无死亡分类|
|noop|211|23975|True|20.0|20.0|无死亡分类|
|noop|307|14697|False|0.0|20.0|night_monster|
|noop|401|15180|False|0.0|19.0|night_monster|
|noop|503|22595|False|0.0|20.0|cave|
|noop|607|20660|False|0.0|19.0|night_monster|
|daytime|11|14846|False|0.0|17.0|night_monster|
|daytime|23|16883|False|0.0|17.0|drown|
|daytime|47|20551|False|0.0|17.0|night_monster|
|daytime|83|15170|False|0.0|17.0|night_monster|
|daytime|149|4070|False|0.0|20.0|other|
|daytime|211|17155|False|0.0|17.0|night_monster|
|daytime|307|15935|False|0.0|20.0|night_monster|
|daytime|401|16177|False|0.0|20.0|night_monster|
|daytime|503|23993|True|16.333334|17.0|无死亡分类|
|daytime|607|22117|False|0.0|17.0|night_monster|
|random_macro|11|3149|False|0.0|19.0|cave|
|random_macro|23|1781|False|0.0|19.0|drown|
|random_macro|47|23998|True|20.0|20.0|无死亡分类|
|random_macro|83|19302|False|0.0|20.0|cave|
|random_macro|149|23997|True|20.0|20.0|无死亡分类|
|random_macro|211|20238|False|0.0|20.0|cave|
|random_macro|307|19574|False|0.0|19.0|night_monster|
|random_macro|401|15370|False|0.0|17.0|cave|
|random_macro|503|23997|True|2.999998|17.0|无死亡分类|
|random_macro|607|16958|False|0.0|17.0|night_monster|

## 数据解释

- 实测动作直方图显示，daytime的10局仅出现turn_right、chop和sneak，没有出现craft_planks、craft_stick或craft_table。因此本轮不能写成“脚本已成功完成采木合成链”。源码含条件合成分支，但本轮未触发；是否实际获得原木，需额外的背包轨迹确认。
- 三组使用相同的10个课程种子，但start_position显示其中9个种子的出生坐标在策略之间不完全一致。比较遵循课程固定种子口径，不能宣称每组都从完全相同的坐标和游戏随机状态起步。

- 本轮中位存活刻数最高的基线为 noop（20795.0刻）；这只是本轮固定10种子的结果。
- noop为空操作；daytime为组内既定白天采木合成脚本；random_macro在课程合法宏动作中均匀采样。
- 这些基线不含神经网络训练，不能用来单独证明主模型的学习效果；组长需用同一口径加入主策略结果。
- 死因沿用课程启发式分类，不能等同逐帧人工鉴定。全天完成采用存活至少23800刻且角色仍存活的规则。
- 存活图的纵轴为游戏刻数；墙钟耗时单列，两者不能混用。

## 异常与重跑

- 按本机记录，正式实验从2026年12月8日12:23:07运行到14:18:21（北京时间），总历时约1小时55分14秒；30次逐局进程耗时合计6913.67秒。

- 没有记录到失败或中断尝试。
- 所有已记录尝试的累计墙钟耗时（包括失败与中断）：6913.7秒；不包括两次运行之间的空闲时间。

原始逐局JSON、进度、完整日志和重跑记录保存在raw/；源码散列与环境信息见manifest.json和environment.json。
