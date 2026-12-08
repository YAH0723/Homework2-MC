# Minecraft三个公共基线：独立执行工具包

负责范围：环境准备 → 真实30局 → 自动统计 → 交付。无需训练模型、下载权重或修改队友代码。

## 先做当前这一步

课程微信群已找到wheel分享：

https://pan.sjtu.edu.cn/web/share/1f599332a2d17bbaa73e6dc6d29f3323

请在Windows浏览器下载文件，保留原文件名，不解压wheel。下载后在Ubuntu执行 `cd ~` 和 `explorer.exe .`，把wheel复制到弹出的家目录。setup.sh会按课程SHA256核对文件，核对成功才安装。本版支持当前root终端和普通用户，安装日志自动保存在setup_logs/。

如需检查已有环境，把工具包解压到Ubuntu家目录，例如 `~/mc_baseline_tools`，运行：

```bash
python3 ~/mc_baseline_tools/local_inventory.py
```

把终端输出反馈给协助你的AI。此命令只检查环境和常用下载目录，不安装软件、不启动游戏。

若已发现可用Python3.8/MineRL0.4.4环境，不需要为了保留wheel重新安装。

## 1. 新安装路径：拿到wheel后运行一次

以下路径中的用户名、盘符按实际文件位置填写。Windows的D盘在WSL中是 `/mnt/d`。

```bash
bash ~/mc_baseline_tools/setup.sh "$HOME/minerl-0.4.4-cp38-cp38-linux_x86_64.whl"
source ~/mc_baseline_tools/activate.sh
```

安装脚本校验wheel的课程SHA256；安装必要系统包；创建独立的 `mc_baselines` 环境；优先使用工具包内已核验的固定团队版本源码，不连接GitHub下载代码，不附带历史训练数据、模型与回放。依赖包仍需联网安装。不改现有OS实验环境或队友主模型。sudo密码须本人在本机输入。默认仓库目录为 `~/projects/Homework2-MC-baselines`。

若旧版报 `Failed to connect to github.com port 443`，下载本次新版工具包并覆盖解压，重新运行setup.sh即可。已安装的系统包和Conda环境会复用；旧版失败留下的prepare目录可暂时保留，不影响新安装。

若旧版工具在环境创建后报 `openjdk_activate.sh: target_platform: unbound variable`，环境已建好。新版覆盖解压后重跑即可；手动修复旧版时，每个代码框分别执行一次：

```bash
cd ~/mc_baseline_tools
```

```bash
sed -i 's/^set -euo pipefail$/set -eo pipefail/' setup.sh
```

```bash
sed -i 's/^set -euo pipefail$/set -eo pipefail/' run_all.sh
```

```bash
bash setup.sh ~/minerl-0.4.4-cp38-cp38-linux_x86_64.whl
```

新版已移除与Conda激活钩子冲突的nounset选项，保留错误退出和管道错误检查。

GitHub main后续更新不会自动改变这次实验的代码。需要换版本时，先重新审查并换结果目录，避免混合不同版本。

## 2. 已有环境路径：不重装，先检查

激活已经装好MineRL的Python3.8 Conda环境，设置Java，并指向你的独立基线仓库：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate 你的已有环境名
export JAVA_HOME="$CONDA_PREFIX"
export PATH="$JAVA_HOME/bin:$PATH"
export BASELINES_REPO="$HOME/projects/Homework2-MC-baselines"
python ~/mc_baseline_tools/prepare_repo.py --repo "$BASELINES_REPO"
python ~/mc_baseline_tools/baselines.py doctor --repo "$BASELINES_REPO"
```

prepare_repo会创建独立的轻量检出；已有同名目录时只校验，不覆盖。不要套用组长README里的 `/home/lenovo/...` 路径。

doctor全部检查通过后再继续。常见缺项包括Python不是3.8、Java不是8、缺MineRL、缺Xvfb/xrandr。报告默认保存在结果目录的 `environment.json`。

## 3. 先做短检验

```bash
python ~/mc_baseline_tools/baselines.py smoke-mock --repo "$BASELINES_REPO"
python ~/mc_baseline_tools/baselines.py smoke-real --repo "$BASELINES_REPO"
```

前者是替身逻辑检查；后者在非正式种子1002上分别启动三个基线，短暂执行动作并退出。两者输出明确标记为诊断，不计入30局，不生成正式成绩。

## 4. 一条命令运行全部30局

如果使用setup.sh装好环境，推荐直接执行下面一条命令，完成检查、首次短测、正式30局和交付打包：

```bash
bash ~/mc_baseline_tools/run_all.sh
```

需要分步控制时再使用下面的Python命令：

```bash
python -u ~/mc_baseline_tools/baselines.py run --repo "$BASELINES_REPO"
```

固定协议：真实MineRL，survive_day，64×64，action_repeat=1，依次运行noop/daytime/random_macro，每种10个固定种子；同一时间仅一个游戏实例。没有默认墙钟截断，正常运行到死亡或环境结束。屏幕可能没有游戏窗口，这是Xvfb离屏运行。

工具逐局调用原课程 `scripts/mcrl.py eval`，随后使用课程原版评分函数汇总。每30秒打印游戏启动或存活进度。单局报错默认重试一次；仍失败则停止，保存日志，不伪装成正常死亡。修复后运行同一条命令，自动跳过已校验的完整局。

**不用一直盯着，但电脑需要供电且不进入睡眠。** Ctrl+C会停止当前尝试并保留已完成局；关闭终端或电脑休眠可能中断当前游戏，恢复后重跑同一命令即可。不要运行两份任务指向同一个结果目录。

这次说明只要求日志和统计，默认不录30局视频，以减少硬盘和内存占用。若组长另外要求基线回放，必须在首次运行时加 `--record`；回放不是本说明里的必交项。

只运行某一基线：在run命令末尾添加 `--agents daytime`。它仍运行该基线完整10种子；其余基线未齐时工具返回“尚未完成”，不是把部分结果当全量。

## 5. 自动汇总和打包

run在30局齐全时自动生成报告、CSV和图表。完成后执行：

```bash
python ~/mc_baseline_tools/baselines.py package --repo "$BASELINES_REPO"
```

输出的 `HANDOFF_READY=...zip` 就是交给组长的压缩包。默认结果目录：

`~/projects/Homework2-MC-baselines/results/public_baselines_ar1_4483053/`

查看文件：

```bash
explorer.exe "$(wslpath -w "$BASELINES_REPO/results")"
```

交付包包括：

- `noop.json`、`daytime.json`、`random_macro.json`：各含完整10种子，保留原始逐局记录字段。
- `BASELINE_REPORT.md`：配置、对比表、逐种子刻数、完成率、最终生命/饥饿、死因与异常说明。
- `per_seed.csv`、`summary.json`、`baseline_comparison.png`。
- `manifest.json`、`environment.json`、`SHA256SUMS.json`：协议、源码散列、环境和结果校验。
- `raw/`：逐局原始JSON、运行命令、进度、日志、失败与重跑记录。
- `reproduction_tools/`：执行和汇总工具。无需附加Minecraft客户端、训练数据或主模型权重。

组长收到后把三份JSON加入最终作业的results目录；基线报告可直接作为总报告的基线实验素材。

## 代码核对结论

审阅仓库：`https://github.com/YAH0723/Homework2-MC`。

固定提交：`4483053e289172e24d44cd0b036e087dd7582ebb`。

- 三个基线互相独立，不需要训练检查点。
- `DaytimeScript.choose`已经实现：搜木、木板、木棍、工作台，随后蹲伏；无需再向组长索取函数。
- 公开的 `mc_rl/macros.py`、观测、评测和评分文件与课程v1.2.0一致；历史训练脚本的掩码优化不用于这次基线。
- CLI默认action_repeat=8、workers=10；本工具显式改为说明要求的1和1。不能直接抄默认示例命令。
- 组长电脑上的环境状态、开发种子成绩和墙钟截断记录不能替代你本机这30局真实结果。

当前工具通过离线检查；真实Minecraft成绩必须等你在本机跑完才能产生。工具包中不包含任何编造的真实成绩。
