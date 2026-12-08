# Minecraft 人工示范采集

## 组员启动

在 WSL2 或 Linux 桌面进入本仓库，激活自己用于课程的 Python 3.8 环境。真实采集需要课程渠道提供的 MineRL 0.4.4 wheel、Java 8 和图形显示。Windows 使用 WSLg。若用 Ubuntu 自带 Python 且缺 Tk，安装相应的 Tk 包。若用 Conda，装在同一环境中。用 `python -m tkinter` 检查窗口能否打开。[课程安装说明](Homework2-Minecraft.md)

```bash
conda activate mc  # 若环境名不同，使用自己的名字
bash scripts/start_human_capture.sh --task wood --seed 1841 --out runs/human-pending/wood-1841-01
```

显式设置了 `JAVA_HOME` 时，启动器优先用其中的 Java。否则会尝试已激活 Conda 环境自带的 Java，再使用 PATH 中的 Java。可先用以下命令练习界面。Mock 不需要真实游戏，产物仅用于工程检查。

```bash
bash scripts/start_human_capture.sh --env mock --task wood --seed 1841 --out runs/human-mock/wood-1841-01
```

每次启动填写新的 `--out`。1841–1846 可作为待审核人工数据的候选地图，先在组内协调训练图和留出图。采集器会拒绝正式十个评测种子。P3.0 用过的 181x、182x 保留作历史验证。

| 任务 | 观察到的目标 | `episode.json` 中的里程碑 |
|---|---|---|
| `wood` | 接近、对准树干并实际拾木 | `log1`、`log3` |
| `craft` | 产出木板、木棍、工作台并放下 | `table`、`placed` |
| `tools` | 实际产出或装备工具 | `sword`、`wield`、`pickaxe` |
| `hunt` | 击中猎物并拾取肉 | `meat1` |
| `eat` | 在未满腹时装备并吃下拾到的肉 | `hold`、`ate`，另核对肉减少 |
| `shelter` | 实际下降、消耗材料封顶，再安全停留 | `dig3`、`sealed`、`stay` |

## 操作和交接

- 点击合法动作，或输入界面中对应的编号后按 Enter。方向键控制移动和小幅转向，空格前跳。合成、放置和装备可点对应按钮。
- 每步之后观察实际位置、背包和任务反馈。优先记录目标可见、执行结果清楚的片段。正确恢复后的动作和失败前缀都可保留。点击 **保存并结束** 写出轨迹。
- 用命令验收保存目录。输出会核对文件格式、动作标签、合法掩码、日志和种子，并列出实际里程碑。

```bash
python -m scripts.check_human_demo runs/human-pending/wood-1841-01
```

将同一目录的 `demo.npz`、`steps.jsonl` 和 `episode.json` 一起交接。`demo.npz` 包含执行前的 `pov`、`vec`、`mask`、实际动作 `labels` 与种子 `groups`，与 BC 加载入口兼容。真实人工数据放在独立目录，标记为 `human_pending_ta`，助教明确许可后再纳入正式训练。
