# Minecraft 人工示范采集

在 **Windows PowerShell** 粘贴下面一行，会从 E 盘承载的 Ubuntu 项目启动采集窗口。等待 Minecraft 重置后，窗口显示当前画面、生命、饥饿、朝向、背包和此刻合法的宏动作。用采集窗口操作即可。

```powershell
wsl.exe -d Ubuntu-22.04 --cd /home/lenovo/projects/Homework2-MC -- env JAVA_HOME=/home/lenovo/miniconda3/envs/mc PATH=/home/lenovo/miniconda3/envs/mc/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin /home/lenovo/miniconda3/envs/mc/bin/python -m scripts.collect_human --task wood --seed 1841 --out runs/human-pending/wood-1841-01
```

每次启动开始一条新轨迹。更换技能时改 `--task`，更换地图时改 `--seed`，同时给 `--out` 一个没有使用过的目录名。与组内记录对照，避免训练地图和留出地图重叠。1841–1846 可作为待审核的人工作业数据地图。正式评测种子 11、23、47、83、149、211、307、401、503、607 禁止用于采集。P3.0 的 181x、182x 分别保留给开发验证和独立短测。

| 选择 `--task` | 目标 | 在结果中检查 |
| --- | --- | --- |
| `wood` | 接近原木、对准并拾取 | `milestones.log1`、`log3` |
| `craft` | 木板、木棍、工作台并放下 | `milestones.table`、`placed` |
| `tools` | 使用工作台制作工具并装备 | `milestones.sword`、`wield`、`pickaxe` |
| `hunt` | 击中猎物并拾取肉 | `milestones.meat1` |
| `eat` | 拾肉后在未满腹时装备并吃下 | `milestones.hold`、`ate`，肉的数量应减少 |
| `shelter` | 挖掘、封顶、在坑中停留 | `milestones.dig3`、`sealed`、`stay` |

- 可点击动作按钮，或将编号输入底部文本框并按 Enter。方向键上、下用于前进、后退，左右用于小幅转向，空格用于跳着前进。合成、装备、放置、挖掘等使用窗口的按钮或编号。当前不可用的动作不会记入示范。
- 在有效动作后看画面、背包和任务反馈再决策。尽量展示正常的接近、对准、操作和实际结果。失误后有明确恢复动作也可保留，后续可单独筛选。
- 点击 **保存并结束** 或关闭采集窗口。达到任务结束状态时，窗口会停止接收动作，仍可点保存结束。提前结束的有效片段照常保存，并标记为人工截断。启动后还没执行合法动作时，只有元数据和日志。

Windows 资源管理器可打开：

```text
\\wsl.localhost\Ubuntu-22.04\home\lenovo\projects\Homework2-MC\runs\human-pending
```

在每条轨迹目录打开 `episode.json`，核对 `task`、`seed`、`episode.success`、`episode.milestones` 和 `row_stop_exclusive`。技能没有全部完成时，里程碑和 `steps.jsonl` 仍可证明某些局部动作的成效。`demo.npz` 保存决策前观测、合法动作掩码和实际选择，可用原 BC 接口加载。交接时把这三个文件放在同一个目录。

若窗口未出现，先等 Minecraft 冷启动结束，再检查 PowerShell 终端的错误信息。当前项目使用已安装的 Ubuntu-22.04 与现有 `mc` 环境，采集时只开一个 Minecraft。

人工轨迹默认标注 `human_pending_ta`，独立于规则教师数据存放。助教明确许可后再纳入正式训练，并在实验中列出来源。
