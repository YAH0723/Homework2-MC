# Codex VLM 逐拍采集接口

工作树新增 `scripts/collect_vlm.py`，复用现有 `TaskEnv`、宏动作、向量和回放格式。此接口只执行发来的单个宏动作。`collector-live.py` 是三局现场所用的代码副本，当前工作树版额外在归档后清空可用动作列表。

## 启动

在项目 WSL 目录运行以下命令。使用非官方种子、独立新目录。已有 Minecraft 时先结束原会话。启动器检查单环境。

```powershell
wsl.exe -d Ubuntu-22.04 --cd /home/lenovo/projects/Homework2-MC -- bash runs/p5-r1-vlm-20261208/start.sh minerl shelter 1814 runs/vlm-local/shelter-1814-new 75
```

首次启动等待 `current.json` 生成。它给出 `revision`、状态、合法动作和 `frame`，从相同目录读取该 PNG。工作树中启动器调用已安装的 `mc` 环境下 `python -m scripts.collect_vlm`。也可切换 `--env mock` 仅用来检查接口，归档环境字段可区分实机。

## 每次一个动作

Windows 另一命令行读取状态和对应帧，人工看图判定后才发命令。下面的调用演示单个输入形状。应按真实当前画面改动作和理由。

```powershell
$episode = '\\wsl.localhost\Ubuntu-22.04\home\lenovo\projects\Homework2-MC\runs\vlm-local\shelter-1814-new'
$client = 'E:/Homework2-MC/runs/p5-r1-vlm-20261208/client.ps1'
& $client -Episode $episode
& $client -Episode $episode -Macro 'dig_down' -Reason '现场观察的依据'
& $client -Episode $episode -Finish
```

客户端通过原子替换发送 `request.json`，字段 `id`、`revision`、`op`，对 `step` 另需 `macro` 和 `reason`。`op=status` 只读状态，`op=finish` 归档回放并关闭环境。过期版本、重复请求 ID、非法动作和超过限额均拒绝。原始数组和日志逐步保存，轨迹完成后无需重新跑游戏就能审计和回放。Windows 镜像的 [采集源码](collector-current.py)、[本轮现场源码](collector-live.py)、[客户端](client.ps1)、[启动器](start.sh) 可用于复现。
