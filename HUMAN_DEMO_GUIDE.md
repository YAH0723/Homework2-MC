# 用键鼠采集 Minecraft 示范

## 第一次启动

Windows 打开 PowerShell，输入 `wsl -d Ubuntu-22.04`。进入自己克隆的小组仓库根目录，使用已有课程环境。下面以环境名 mc 为例。先提交或备份自己的本地修改，再更新 main。

```bash
git switch main
git pull --ff-only
conda activate mc
python -c "import tkinter; from PIL import ImageTk"
bash scripts/start_human_capture.sh --task survive_day --seed 7422 --resolution 512 --checkpoint weights/policy.pt
```

需要 WSLg 或 Linux 桌面、Tk、Pillow、PyTorch 和[课程 MineRL 环境](Homework2-Minecraft.md)。缺 Tk 时在对应 Conda 环境安装 tk，缺 Pillow 时安装兼容 Python 3.8 的 Pillow。不要用 xvfb-run 启动人工窗口。只练键位可追加 `--env mock`，模拟画面只有 64。纯手动可去掉 checkpoint。仓库自带权重只用于演示接管，需要指定其他学生时传入对应的可信 pt 文件。

每次启动自动新建 runs/human/任务-种子-时间。也可用 `--out runs/human/my-first` 指定空目录。任务可选 wood、craft、tools、hunt、eat、shelter、survive_day。希望连续采木再合成就选 survive_day，短任务达到目标可能直接结束。正式十种子已禁用。

## 操作

默认用键盘控制视角，鼠标自由移动。画面内第一次左击就会挖掘。默认手动，没人操作时不自动前进。

|操作|效果|
|---|---|
|方向键|每次 5°，点按微调，长按连续转动|
|I / K、J / L|上下、左右每次 15°，支持长按|
|Q / E|向左、向右快速转 60°，每次按键只执行一次|
|W A S D|前、左移、后、右移，长按持续，可斜走|
|空格、W 加空格、Shift|跳、向前跳、原地蹲伏|
|按住左键 / 右键|持续挖掘 / 使用手持物。长按挖树时尽量保持对准|
|C、F、X|回正、长砍、一次攻击|
|Esc|释放鼠标、停止自动控制并清除待执行输入。可点右侧按钮合成、装备、放置和封顶，灰色表示当前不可用|
|Tab 或右侧切换按钮|加载权重后在学生自动运行与人工接管之间切换。学生运行中直接按移动键或点击动作也能接管|
|F11 / F10|切换全屏 / 保存并退出，也可直接点关闭|

**推荐采法**。让学生先跑，看到卡树、转过头或合成停滞，按 Tab，等当前动作结束并看清画面，亲自完成纠正及后续几步。确认库存、位置或里程碑变化，再交回学生。记录失败原因，保留原始目录。不要把整局成功归给某一方。

如需旧鼠标视角，启动时加 `--mouse-look`，首次点击捕获鼠标，Esc 释放。

**手感限制**。窗口在动作中逐游戏刻刷新。模型每次仍选一个离散动作，一拍通常 8 刻。移动与转向同时输入时交替执行，组合键只支持表中组合。长宏可能跨多拍，松键、接管、退出都要等当前宏结束。需要频繁调整时用左键短挖，少用 F。卡顿时先降到 256，再试 128。窗口放大不增加源细节。课程环境最高 512×512。

## 保存、验收和交给组长

等终端打印 Saved。把下面路径换成终端显示的本局目录。

```bash
D=runs/human/my-first
python -m scripts.check_human_demo "$D"
python -m scripts.export_human_demo "$D" --size 128
```

检查 samples、actions、success、milestones、来源和结束方式。格式通过只代表数据对齐。检查回放时依次查看 frames 中的 pov 与 steps.jsonl，最后一帧见 final.png。每个目录整体压缩交给组长，避免只交 NPZ 丢掉来源。大文件不要提交到公共 Git。

- frames 每步保存执行前原生 RGB、状态向量、合法掩码、执行者、种子和实际动作。准星和窗口文字不会写入图像。
- steps.jsonl 保存执行顺序、学生建议 proposal、执行者 actor、前后状态和里程碑。学生步的 bc_row 为空。episode.json 含任务、权重摘要和动作顺序。
- demo.npz 在正常退出时生成，只含人工执行行，字段为 pov、vec、mask、labels、groups。纯学生局没有示范文件。人工误操作仍需筛选。异常中断可用 export 命令从完整日志行另存，单独标记未完轨迹。
- 默认训练尺寸 64，兼容旧数据。原生 512 可直接另导出 128、256、512，生成独立 demo-尺寸.npz。也可启动时指定 `--size 128`。同一训练批次必须统一尺寸。同一局不同尺寸不能跨训练和验证。高分辨率占用更多磁盘及导出内存，建议按技能分短局。
- 原 0–32 编号不变，33–44 依次为左右横移、前左、前右、后左、后右、跳、短挖、左微调、右微调、上微调、下微调。旧模型推理仍只能选择旧动作。随机公共基线沿用原动作集合。新模型推理也要使用更新后的代码。

## 训练交接

人工数据待助教许可。工程测试和 mock 数据不得混入。默认按地图分组，种子除以 20 余 1 的地图进入验证，其他进入训练。组内先分地图，例如 7421 验证、7422 训练，多张地图覆盖相同技能。保留独立测试地图。以下仅在获准并完成质量筛选后使用，替换示例目录为实际路径。

```bash
python -m scripts.mcrl bc --device cpu --pov-size 64 --init weights/policy.pt \
  --demos runs/human/train/demo.npz runs/human/val/demo.npz \
  --epochs 1 --run runs/human-bc-trial-01
```

BC 命令自动扩展旧动作头，旧示范的新增掩码位补 False。新增动作初始偏置较低，先检查各类召回和独立地图表现。训练 128 时换成对应导出文件、设置 --pov-size 128，去掉 64 权重初始化或改用同尺寸权重。高清缩小后的画面和直接渲染低分辨率可能存在差异，最终必须以目标分辨率闭环复测。
