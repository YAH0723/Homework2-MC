# Homework2-MC 启动状态

验收日期：2026-12-06（北京时间）。课程原版环境、单测和真实 Minecraft 重置、短动作、退出均已通过。

## 环境和源码

- Windows 材料目录：`E:\Homework2-MC`。Ubuntu 22.04.5 LTS（x86_64、WSL2）的虚拟磁盘已核实为 `E:\WSL\Ubuntu-22.04\ext4.vhdx`。
- `docker-desktop` 仍是原有默认发行版，保持 WSL2 和 Stopped 状态，注册数据路径与安装前一致。
- Ubuntu 默认用户为 `lenovo`。实际仓库为 `/home/lenovo/projects/Homework2-MC`，Windows 可通过 `\\wsl.localhost\Ubuntu-22.04\home\lenovo\projects\Homework2-MC` 访问。
- 官方远程为 `https://github.com/SeasonMist/Homework2-MC.git`，检出 `v1.2.0`，提交 `3add573f62ec1aad576012ef38c02cc73bac0edb`。该检出固定在标签对应的提交上。
- `mc` 环境位于 `/home/lenovo/miniconda3/envs/mc`。实测 Conda 26.9.4、Python 3.8.20、OpenJDK 1.8.0_514、MineRL 0.4.4、Gym 0.17.3、NumPy 1.24.4、PyTorch 2.4.1+cpu。
- MineRL 使用课程 Linux/Python 3.8 wheel。SHA-256 为 `23cc9124b72fcb6641a8666174aabac4b98f73ece37645e16193f272770c205d`，与课程公布值一致。

## 配置和故障处理

1. 从 PowerShell 运行 `wsl --install -d Ubuntu-22.04 --location "E:\WSL\Ubuntu-22.04" --no-launch`，然后初始化默认 Linux 用户。
2. 在 Ubuntu 安装课程所列系统包及 Xvfb、xauth。Git HTTPS 首次传输在 WSL 内发生 TLS 中断，按次使用 `git -c http.version=HTTP/1.1 clone --branch v1.2.0 --single-branch https://github.com/SeasonMist/Homework2-MC.git Homework2-MC` 后成功。
3. 用 `conda create -y -n mc --override-channels -c conda-forge python=3.8 openjdk=8 pip` 建环境。PyTorch 通过官方 CPU wheel 索引装 `torch==2.4.1`，随后用 `python -m pip install -r requirements.txt /mnt/e/Homework2-MC/materials/minerl-0.4.4-cp38-cp38-linux_x86_64.whl` 安装课程 wheel 和其余依赖。
4. 运行 `python scripts/install_compat.py`，兼容脚本写入当前 Conda 环境的 `sitecustomize.py`。NumPy 别名验证输出 `True True`，`python -m pip check` 未发现依赖冲突。
5. 真实环境首次重置失败。调试日志显示 LWJGL 2 在 `LinuxDisplay.getAvailableDisplayModes` 遇到空显示列表，Xvfb 的 `XOpenDisplay` 测试通过，当时系统缺少 `xrandr`。在 Ubuntu 补装 `x11-xserver-utils` 后，`xvfb-run -a xrandr --query` 能列出 1280×1024 显示模式，原冒烟脚本复测通过。

## 验收结果

| 项目 | 实测结果 | 证据 |
| --- | --- | --- |
| 原版单测 | `python -m unittest discover -s tests -v`，共 58 项，52 通过、6 跳过、0 失败，退出码 0。5 项因学生 TODO 跳过，1 项为可选自创任务。 | `runs/bootstrap/unittest.log` |
| 得分表 | `python scripts/mcrl.py tables` 退出码 0，生成 `docs/score_tables.md`、`docs/score_tables.json`、`docs/score_tables.html`。 | `runs/bootstrap/tables.log` |
| Minecraft 重置 | `REAL_ENV_RESET_OK`，真实观测包含 `pov`、`equipped_items`、`inventory`、`life_stats`、`location_stats`，画面为 64×64×3。 | `runs/bootstrap/minecraft-smoke.log` |
| Minecraft 短动作 | 种子 11，仅用于课程环境验收。使用 `action_repeat=8`、`strip_reward=True`，执行一次空操作、两次前进。累计游戏步为 8、16、24，三次均未终止，生命和饥饿值均为 20。 | `runs/bootstrap/minecraft-smoke.log` |
| Minecraft 退出 | `REAL_ENV_CLOSE_OK`，冒烟命令退出码 0，耗时 40 秒。测试前后均无该用户的 Java 或 Xvfb 进程。 | `runs/bootstrap/minecraft-smoke.log` |

安装与故障日志也在 `runs/bootstrap/`，包括 `apt.log`、`apt-x11.log`、`pip-torch.log`、`pip-deps.log`、`numpy-compat.log`、`xrandr.log` 及最初失败的 `minecraft-smoke-initial.log`、`minecraft-smoke-diagnostic.log`。冒烟脚本保存在同目录。

## 复现与交接

从 PowerShell 进入项目：

```powershell
wsl -d Ubuntu-22.04 --cd /home/lenovo/projects/Homework2-MC
```

在 Ubuntu 项目根目录执行：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate mc
export JAVA_HOME="$CONDA_PREFIX"
export PATH="$JAVA_HOME/bin:$PATH"
python -m unittest discover -s tests -v
python scripts/mcrl.py tables
xvfb-run -a python -u - < runs/bootstrap/minecraft_smoke.py
```

本轮未改动课程跟踪文件、算法或评测逻辑。五项学生 TODO 仍待后续，未采集训练数据、启动训练或运行正式评测。PyTorch 本轮只验证 CPU 环境。两份状态文件分别位于 Ubuntu 仓库根目录和 `E:\Homework2-MC\PROJECT_STATUS.md`。

## 阶段二：路线 3 源码审查与 Mock 预检

2026-12-06（北京时间）。继承第一阶段的 Ubuntu、`mc` Conda 环境和课程提交 `3add573f`。课程说明要求最终提交的代码由学生本人编写，材料中没有新增的 AI 辅助范围说明。本轮完成源码分析、实现思路、测试设计和框架预检，课程跟踪文件没有修改。

### 五个 TODO 与实现审核要点

| 函数 | 当前状态 | 实现思路与框架约定 |
| --- | --- | --- |
| `mc_rl/agents.py` 的 `DaytimeScript.choose` | 待学生实现，调用到达原有 TODO。 | 搜木阶段只在 `sun > 0.5` 时在转向与对方块的持续挥击之间切换，用现有宏动作和 `turns`。背包确认原木后进入基础合成，按物资满足木板、木棍、工作台，最后保持 `sneak`。制作木棍会消耗两块木板，缺料时仍需完成采集与转换，避免已有部分材料时卡住。只用标准观测，遵守课程基线对进食、打怪、挖洞的限制。 |
| `mc_rl/expert.py` 的 `Expert.survival_strategy` | 待学生实现，`nightfall` 和 `survive_day` 均到达原有 TODO。 | 决策顺序可按“处理危险 → 已承诺庇护则完成封顶或守住 → 饥饿且有肉则进食 → 预留入夜庇护时间 → 白天采集或狩猎”审查。复用 `chop_toward`、`craft_chain`、`get_sword`、`hunt`、`eat`、`shelter` 和 `wander`。用背包、`tracker` 里程碑和 `mem.ticks` 判定进度。狩猎先造木剑，进入竖井后按 `self.committed` 保持承诺。防止在采集、合成、狩猎之间每拍反复切换。特权观测只可用于教师。 |
| `mc_rl/imitation.py` 的 `bc_step` | 待学生实现，BC 和 DAgger 重拟合都在此停止。 | 伪代码为清理旧梯度 → 用带掩码的策略 logits 算带类别权重的交叉熵 → 反传 → 裁剪全局梯度范数 → 优化器更新 → 返回标量。调用侧已剔除越界和被屏蔽的教师标签，权重按训练桶统计。交叉熵的加权均值分母为本批标签所对应权重之和。BC 只监督策略输出。 |
| `mc_rl/ppo.py` 的 `compute_gae` | 待学生实现，PPO 收集首批 16 步后在此停止。 | 单环境从末端倒推。用 `m_t = 1 - done_t`，`δ_t = r_t + γ m_t V_(t+1) - V_t`，`A_t = δ_t + γ λ m_t A_(t+1)`，`R_t = A_t + V_t`。开放轨迹尾部用 `last_value`。采样器已在带 `final_obs` 的截断或可恢复崩溃处把 `gamma * V(final_obs)` 加到该步奖励，GAE 对该步切断递推，避免用下一局重置观察自举或重复补值。真正终止不补值。 |
| `mc_rl/ppo.py` 的 `ppo_loss` | 待学生实现，原版预检未执行到此函数。 | 对多样本优势用稳定标准差归一化，单样本保留原优势。用合法动作的分类分布计算新 logp 和熵，概率比为 `exp(new_logp - old_logp)`。最小化负的裁剪策略目标，加 `vf_coef * MSE`，减 `ent_coef * entropy`。只有系数为正且标签索引合法并通过掩码时才对该子集算教师交叉熵与命中率。先判标签范围再索引掩码。返回框架读取的 KL、裁剪比例和各损失分量，熵只计合法动作。 |

### 实现提交后的测试设计

- **白天基线。** 对太阳亮度 0.5 两侧、无原木、木板不够、已有工作台和跨局重置做动作表测试。模拟原木被转为木板后的短窗口，验证不会直接回到初始状态。检验所有状态下都不选挖掘、放置庇护、进食或战斗动作。
- **教师调度。** 固定构造有木无桌、无肉无剑、低饥饿有肉、临近入夜和已封顶状态，检验优先级及合法宏动作。区分 `attack` 的按下与松开和 `chop` 的持续挥击。真实轨迹重点看长时间原地转向、没有里程碑的重复合成、拿到肉后是否入包和吃下、入夜前是否实际封顶。
- **BC 梯度。** 用两类不同权重的可手算小批量验证加权均值。调用前后分别快照 `pi`、共享特征和价值头，验证策略参数变化、梯度和损失有限、独立价值头不受 BC 监督。第二批检查梯度没有累加，裁剪阈值生效。
- **GAE 边界。** 复用课程的 `[0.59, -0.5, 2.4]` 样例。另设 `r=1, V=0.5, gamma=0.9, V(final_obs)=2`，真终止应得 `A=0.5, R=1.0`，截断在采样器补值后应得 `A=2.3, R=2.8`。提高后一局首状态价值，前一局末尾结果保持一致。
- **PPO 更新。** 测试正负优势两侧的裁剪、单样本、恒定优势、非法动作掩码和教师标签 `-1`、越界、被屏蔽、合法四种输入。对相同数据比较 `bc_coef=0` 与正系数的损失和策略头梯度，检查梯度和指标有限。预热应只改变价值头。实际策略更新需同时满足日志出现 `value_only=0` 和有效模仿统计，并验证 `pi.weight` 或 `pi.bias` 发生有限变化，避免 KL 提前结束或仅更新价值头造成误判。
- **评测接口。** 学生的 `submission.py` 建好后，从不同当前目录验证权重相对其文件路径加载，在 `AgentEnvView` 下覆盖 `action_repeat=1/8`、跨局记忆重置、合法底层动作和 64×64 观测。用实际训练生成的 checkpoint 复验。
- **测试现状。** 第一阶段全量基线仍是 58 项、52 通过、6 跳过、0 失败，本轮未重复运行。6 项分别为 `test_bc_then_ppo_smoke`（目前先遇到 `bc_step`）、`test_policy_agent_matches_eval_interface`（白天脚本）、`test_gae_matches_hand_computation`、`test_ppo_loss_is_finite_with_single_sample`、`test_expert_survives_mock_day`，以及始终可跳过的 `test_my_task_is_a_valid_score_table`（可选扩展）。课程的基础设施测试仍统计五个 `TODO(学生)` 标记，后续保留相应说明注释即可保持发布结构检查的含义。现有 BC→PPO 用例没有断言策略头更新或正的模仿系数，需要用上述检查补足。

### 本轮 Mock 实测与产物

运行目录为 `runs/stage2-preflight-dbe59961/`。使用课程自带 `SubprocVecEnv`、CPU、1 个 worker、64×64。世界种子均与官方评测种子分离。详细数据见 `result.json` 和 `probe.log`。

| 步骤 | 本轮结果 |
| --- | --- |
| 课程既有 `wood` 教师示范 | 种子 1002 训练桶和种子 1001 验证桶各 72 条，合计 144 条。所有教师标签均通过当步动作掩码，观测向量有限。已完成的 7 个 Mock 采木局均达到任务 100 分，保存 3 个 HTML 回放。这是内置采木技能，生存教师仍待实现。 |
| BC | 实测只传一个桶会得到 `Need train and held-out seeds`。合入两个桶后成功进入训练循环，停在原有 `bc_step`。没有拟合结果。 |
| DAgger | 用 `beta0=0` 隔离学生执行分支，32 条中有 30 条教师标签与学生实际执行动作不同，教师标签和学生动作都通过掩码。累计数据为 144+32=176 条，保持 104 条训练、72 条验证。官方 `run_dagger` 在重拟合停于 `bc_step`，无 `bc.pt`。要保留初始示范，必须显式传两个 `--demos` 文件，`--init` 只恢复模型。 |
| 混合 PPO | 使用正的 `bc_coef=0.5` 并关闭预热，完成 16 个 Mock 决策步后在 `compute_gae` 停止。没有损失、梯度、优化更新、持续模仿损失或训练 checkpoint 的实测结果。 |
| 权重往返与推理 | 保存并重载随机初始化的 `untrained_io_fixture.pt`，参数逐张量一致且有限。使用正式 `AgentEnvView` 和课程 MineRL 动作空间，在 repeat 1 和 8 各取得 8 个合法动作，观察到跨环境重置记忆。未生成学生 `submission.py`。 |

- 示范文件：`demo_1002.npz`、`demo_1001.npz`，以及对应 `*_episodes.jsonl` 和 `wood_*/replays/`。DAgger 新样本在 `dagger_probe/dagger_00.npz`。PPO 失败前的设置保存在 `ppo_probe/config.json`。
- 资源：整个 Python 预检约 2.47 秒，进程树 RSS 峰值采样约 1257.4 MiB（50 毫秒间隔，合计值可能重复计算共享页）。两批采木示范约 56.3 和 792.3 样本/秒，首批包含 worker 冷启动。DAgger 的 0.11 秒只覆盖采集到重拟合入口。以上为 Mock 数据，真实采样速度、内存和训练耗时待测。
- 复现命令：`PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python runs/<新目录>/probe.py`。先把现有 `probe.py` 复制到一个新目录，保留本轮证据。

### 第一次完整端到端运行的参数和通过标准

1. 先由学生补齐五个 TODO，或提供课程明确允许的 AI 辅助范围。运行全量原版单测及上述边界用例，记录剩余跳过项。科研或性能解释以实测结果为准，当前瓶颈为缺失的核心函数，真实运行的性能瓶颈尚无数据。
2. 用独立目录完成 Mock 完整链路。单环境时分别固定一个种子采一批，确保 BC 的训练桶与验证桶都有有效标签；默认验证桶为 `seed % 20 == 1`。DAgger 同时用 `--init` 与 `--demos`，在只跑一轮时显式给 `--beta0 0.5` 等小于 1 的值。PPO 显式传正的 `--bc-coef`。建议首个 Mock 跑 `--rollout-steps 32 --critic-warmup 0 --total-steps 128 --epochs 1` 以直接检查策略更新，另用隔离测试验证预热。从 PPO `metrics.jsonl`、有效标签计数、梯度和更新前后权重共同判断，并用实际 `last.pt` 测学生提交接口。
3. Mock 全链路通过后才进入真实 Minecraft，本轮没有启动真实教师或正式评测。先运行少量真实教师轨迹做质量检查，选实际覆盖采集、合成、狩猎、进食、入夜和庇护的任务及独立种子。短采样若没有自然结束的局，需单独记录动作轨迹和里程碑，因为课程采集器默认只有结束的录制局才保存回放。发现连续转向、重复无效合成或夜前无庇护，先定位对应种子、决策点和状态。
4. 真实阶段保持 CPU、单环境、单 worker、64×64。示范总计最多 512 个决策样本，DAgger 一轮最多 256 步，每次拟合最多 3 个 epoch，PPO 最多 1024 步或 8 局，先到即停。真实实验累计最多 45 分钟。示范分独立小批落盘并分别核对种子与标签；用 `decision_steps` 计预算，另记 `ticks`、局数、进程树 RSS、决策步/秒和阶段耗时。短程没有 `best.pt` 时用实际 `last.pt` 验接口。


## 阶段二续跑：路线 3 实现与验收

据本轮用户确认，课程允许 AI 辅助编写核心代码，由学生最后审阅。本轮在原课程提交 `3add573f` 的 WSL 工作树中实现五个 TODO 和提交入口。第一阶段环境沿用既有安装。

### 已完成的代码与测试

- `mc_rl/agents.py` 实现公共白天基线。只用标准观察，日照高于阈值时才搜木，用现有宏动作转换材料、制作木棍和工作台，完成后蹲下。
- `mc_rl/expert.py` 实现生存教师调度。复用采集、工作台、木剑/木镐、狩猎、进食和庇护技能，控制最迟放弃地面活动的时间。完整一日 Mock 轨迹曾暴露一个既有技能冲突：封顶后装备肉，`shelter` 下一拍又改装备木镐，持续切换导致零次进食。修复后先判断封顶并进食，再为挖掘装备木镐。Mock 种子 3 复测两次实际进食、存活 24,000 刻，生命 20、饥饿值 9、任务分 90。
- `mc_rl/imitation.py` 实现带类别权重的 BC 交叉熵、反传、全局梯度裁剪和优化器步。
- `mc_rl/ppo.py` 实现逐环境 GAE、掩码下的 PPO 策略与价值损失、熵、有效标签持续模仿损失。更新日志增加裁剪前梯度范数，并在梯度非有限时明确失败。GAE 使用采样侧已补值的截断奖励，`done` 切断跨局递推。
- `submission.py` 从自身目录下的 `weights/policy.pt` 加载模型，使用原有 `PolicyAgent` 展开底层动作，读取模型分辨率并跨环境重置。不改动 `survive_day/`、`mc_rl/tasks.py` 或原版测试。
- 最终代码全量单测 58 项，57 通过、1 跳过、0 失败、0 错误。唯一跳过为可选自创任务 `test_my_task_is_a_valid_score_table`。加测类别权重手算梯度、正负优势两侧裁剪、截断自举、无效教师标签梯度隔离及纯价值头预热。日志在 `runs/stage2-route3-reviewed-1796551697216/unittest.log` 与 `boundaries.log`。

### 修正后的 Mock 完整链路

运行目录 `runs/stage2-route3-reviewed-1796551697216/mock/`。训练种子 1002、验证种子 1001 各 112 条教师示范，使用 CPU、单环境、64×64。BC 和 DAgger 均 3 个 epoch。DAgger 一轮 64 步，累积 288 条，33 条的教师标签不同于执行动作；显式传入初始示范与初始权重。BC 与 DAgger 的策略头权重 L2 改变量分别约 0.02041、0.02141。PPO 用 128 决策步、2,144 游戏刻，含 1 次价值头预热和 3 次混合策略更新。策略头 L2 改变量约 0.03520，有效教师标签 100%，模仿损失约 2.748–2.856。观测、参数、实际策略更新的损失和检查过的梯度均为有限值。

Mock 的 `ppo/last.pt` 在独立目录通过原版提交入口加载，跨不同工作目录测试，repeat 1 和 8 共输出 32 个合法底层动作。Mock 权重留在实验目录。采样、拟合和关停约 3.08 秒，进程树 RSS 采样峰值 1,312.77 MiB。实际配置、示范、权重、回放、看板和汇总见相应运行目录及 `result.json`。

### 真实短程实验

第一轮在一日 Mock 揭示封顶后进食故障时主动中断，保全在 `runs/stage2-route3-1796551264772/minerl/`。种子 1002 的 128 条完整示范达到采木和工作台里程碑，初始阶段无失血。种子 1001 只记录到 80 条的最近一次落盘。中断轮没有启动真实 BC、DAgger 或 PPO，实测运行约 191.8 秒。预算按旧轮最大 256 条保守扣减。

修正后的真实短程 BC → DAgger → PPO + 持续模仿已完成，运行目录为 `runs/stage2-route3-reviewed-1796551697216/minerl/`，CPU、单环境、64×64、训练和验证种子与正式评测集合不相交。实际部署权重为仓库根目录 `weights/policy.pt`，与真实运行的 `ppo/last.pt` 字节一致，SHA-256 为 `168ba8dfe7f6f7c3fb632683ca3faa0a7ff36163450b4056ea636abc38b3fac6`。真实短程没有可用于选优的完整局，使用最后权重。

| 阶段 | 实际结果 | 产物（相对真实运行目录） |
| --- | --- | --- |
| 教师示范 | 在种子 1002 和 1001 分别采 128 个决策样本，共 256。两批均完成采木、工作台、木剑和木镐，无死亡、失血或环境崩溃。1002 到 1,584 游戏刻，记录到狩猎攻击和肉类入包；1001 到 1,336 刻，木镐后 73 步中 57 次转向，最长连续转向 15 步，未观察到狩猎攻击。两条短前缀没有覆盖真实进食或日落庇护。 | `demo_1002/demo.npz`、`demo_1001/demo.npz`、各自 `replays/teacher_sample_prefix.html`、`teacher-trace-review.json` |
| BC | 3 个 epoch，世界种子隔离为 128 训练和 128 验证。训练损失 3.022→2.989。按现有验证规则选第 1 轮，验证准确率 28.9%，稀有动作准确率 0%。策略头权重 L2 改变量 0.02271。 | `bc/bc.pt`、`bc/history.json` |
| DAgger | 单轮 64 个决策步，`beta0=0.5`，累计 320 条，192 训练和 128 验证。35 条的教师标签不同于执行动作。重新拟合 3 个 epoch，选用模型的验证准确率 28.9%，稀有动作准确率 0%，策略头权重 L2 改变量 0.02295。 | `dagger/dagger_00.npz`、`dagger/dagger_history.json`、`dagger/bc.pt` |
| 混合 PPO | 128 个决策步、2,048 游戏刻、0 完整局，1 次价值头预热和 3 次混合策略更新。后 3 次有效教师标签均为 100%，模仿损失为 2.855–2.873，策略头权重 L2 改变量 0.03542。验证了有限损失和梯度。 | `ppo/last.pt`、`ppo/config.json`、`ppo/metrics.jsonl`、`ppo/dashboard.html` |
| 提交入口 | 从别的工作目录导入仓库根的 `submission.py`，实际加载真实短程权重。用正式动作空间和受限环境视图，在 Mock 观察下验证了 repeat 1 和 8 共 16 个合法动作。训练进程及 Java、Xvfb、MineRL 进程监控均已退出。 | `installed_submission.json`、`submission_check/` |

- **资源与预算。** 两批真实示范分别耗时 99.84 秒和 63.62 秒，约 1.28 和 2.01 决策步/秒，冷启动计在首批。BC 耗时 0.58 秒，DAgger 采样和重拟合耗时 59.88 秒，PPO 耗时 70.44 秒（约 1.82 决策步/秒）。修正后真实运行约 298.02 秒，连同中断轮约 489.82 秒，进程树 RSS 采样峰值 3,630.03 MiB（约 3.55 GiB）。两轮示范合计至少 464 条已落盘、按最坏上限不超过 512 个决策，DAgger 和 PPO 用量低于启动预算。
- **当前瓶颈。** 工程耗时主要在真实 Minecraft 采样。模型侧瓶颈是两种子、短前缀的数据覆盖和教师狩猎稳定性，验证桶的稀有技能准确率为 0%。学生先审阅核心代码，再用独立开发种子定位种子 1001 一类的狩猎反复转向，补采高质量的捕猎、进食与入夜庇护轨迹。短程工程链路已通过，正式生存表现、三基线和固定 10 种子评测均待验证。
- **日志与复现。** 本轮源码文件为 `mc_rl/agents.py`、`mc_rl/expert.py`、`mc_rl/imitation.py`、`mc_rl/ppo.py`、`submission.py`。详细产物位于 `runs/stage2-route3-reviewed-1796551697216/`。该目录中的 `run_route3.py`、`verify_boundaries.py`、`real.log`、`mock.log` 和两类环境的 `result.json` 保留了命令配置与证据。旧中断轮保留在 `runs/stage2-route3-1796551264772/`。

## P2：核心审查、教师修复与真实示范

V0 基线封存在 `runs/p2-1796552777103/v0/`，Git 母提交为 `3add573f62ec1aad576012ef38c02cc73bac0edb`。快照包含源码、相对母提交的补丁、V0 权重和真实实验配置，`SHA256SUMS` 已核对。仓库 `weights/policy.pt` 指向 P1 的真实 PPO 最后权重，P2 候选另存于本轮目录。

P2 只修改 `mc_rl/expert.py`。历史种子 1001 回放证实，跳出水面时空气回满导致教师过早返回任务，随后又转回脱险方向。实机复现加入网格证据，确认连续干地后才释放脱险。复现还抓到另一种反转：猎物在约 43°，教师 51.2° 面向危险路线时转到 111.2°，下一步又转回去，位置无变化。修复为避险后先推进三拍再追踪。两项定向回归和全量单测通过，唯一跳过为可选自创任务。精确补丁在 `runs/p2-1796552777103/v1-v0.patch`。

V0 教师示范全来自一个任务前缀，256 条中 90 条转向；合入 DAgger 后为 320 条中 120 条转向。V0 BC 的验证准确率为 37/128，稀有动作为 0/7。P2 另采真实技能示范，按实际里程碑筛选，并用独立真实种子测新旧 BC。

P2 完成。真实总运行 47.57 分钟，单环境进程树 RSS 峰值 2.84 GiB。新增 2,643 条真实示范原始记录，筛选后 763 条训练、20 条验证。补充确认了近距猎物被泥土遮挡时反复短攻击的问题，已复用原有清障逻辑。相对 V0 的最终 Git diff 在 `runs/p2-1796552777103/final-v1-v0.patch`，三项定向回归和全量测试通过（57 通过、1 跳过、0 失败）。

候选 BC 保存在 `runs/p2-1796552777103/bc/bc.pt`。同一 20 条采木窗口上，V0 为 6/20，V1 为 7/20，无稀有验证样本。独立真实对照的采木、合成、庇护，两模型均为 0/3，V1 的 247 次决策全部为前进。P2 未启动 DAgger 或 PPO，未替换 `weights/policy.pt`。下一步优先完善水域出生、合成失败恢复、进食与稀有技能示范，再基于独立真实技能结果决定是否放行。完整对照见 `P2_ANALYSIS.md`。

## P2.1 · BC 动作坍塌与教师可靠性

V1 的 247 次历史真实前进全部由网络 argmax 发出，执行层无替换。对 2,643 条旧观测它仍全部预测前进。已逐张量复现保存的第 1 轮。筛选把训练前进比例推至 41.55%，验证仅为单种子的 20 条采木窗口，无稀有标签。第 1、2 轮验证均为 7/20，旧选轮规则保留第 1 轮。47 条真实小样本可拟合 10 类，参数和梯度验证通过。

原数据 2,643 条，经 1,785 条失败整轨迹、60 条窗口外记录、14 条反向转向和 1 条遮挡攻击排除，保留 783 条。受控候选离线训练观测预测 21 类，真实独立短测仍为 0/3，采木、合成转为重复砍伐。保留 V0、V1 与独立候选，提交权重哈希与既有记录一致。

教师的水域种子 1261 已上岸并完成庇护。查清工作台被砍回背包后仍使用旧位置，加入取回后重新放置，真实控制轨迹已验证取回后再次放置。进食修复疾跑卡住及避险反向覆盖，诊断种子完成真实进食。`mc_rl/expert.py` 与 `mc_rl/imitation.py` 有改动，后者把空稀有验证桶显示为无数据。全量测试 57 通过、1 项可选测试跳过。

实际真实运行 25.07 分钟，1,879 个诊断／候选评估决策，新增落盘 234 条原始诊断标签。进程树峰值 2,934.8 MiB。累计真实 DAgger 64 决策、PPO 128 决策／0 完整局。暂缓扩大 DAgger 与 PPO。完整证据见 [P2_1_ANALYSIS.md](P2_1_ANALYSIS.md)，日志、混淆矩阵、源码差异、权重与回放在 `runs/p2-1-1796556569404/`。

## P2.2 · 示范片段、BC 对照与真实采样

用 P2 与 P2.1 的 2,877 条既有记录建立 274 条可追溯片段，覆盖 6 个种子。其中从旧版整段排除恢复 101 条，54 条有直接技能结果，5 条为可核验的脱困移动。严格片段＋普通采样在三折旧世界离线对照均高于旧筛选基线，温和采样效果依折而异。仍缺能加载的真实进食示范，未选正式 checkpoint。近邻审计和 122 条大角度教师转向记录提示特权导航标签应与可从标准画面判断的动作分别验证。

新增 `scripts/collect_human.py`，真实窗口可选择合法宏动作，自动保存 BC 观测、标签和轨迹元数据。Mock 与真实 Minecraft 各验收 5 步并通过原加载器。实际真人示范尚未采集，纳入正式课程实验等待助教口径。规则教师继续保留。

真实运行 3.19 分钟、197 个决策。1／2 环境吞吐为 4.175／6.259 步每秒，WSL 峰值为 3,729.7／6,523.6 MiB，均无崩溃。双环境时 Windows 可用物理内存点测低至约 501 MiB，停止扩到 4。全量测试 57 通过、1 跳过。历史权重逐一校验，累计真实 DAgger 64 个决策、PPO 128 个决策／0 完整局。下一轮优先做按任务和世界匹配的 BC 补样对照，保留独立实机放行标准。详见 [P2_2_ANALYSIS.md](P2_2_ANALYSIS.md)，证据和研究 checkpoint 在 `runs/p2-2-1796560584445/`。

## P3.0 · 定向示范与混合策略试训练

单环境规则教师新落盘 1,352 条训练候选标签，保留 249 条片段，覆盖采木、合成、工作台回收、水域脱困、庇护和拾肉。锁定的 BC 训练集仍缺真实装备肉和进食样本。锁定短测完成后，最后一次进食补采改用保持短时航向的状态准备。第 288 步记录实际进食，饥饿 19→20，肉 2→1。保存了 42 条筛选片段，其中 1 条装备和 1 条进食，与已锁定的 BC 训练集分开。 人工采集说明已提供，正式使用等待助教许可。

同为 220 条时，补样片段组未超过旧筛选。使用全部 469 条的候选在 8 个独立开发地图、161 条验证记录上选轮分数 40.22%，类别平均召回 37.30%。候选 \`bc-targeted-full.pt\` 和旧筛选对照均已锁定。补样全量候选在独立短测中有 1/6 项取得里程碑、0/6 项完成。跨地图的可重复进展没有达到混合训练门槛。补样全量权重作为开发候选保留。 独立技能门槛未通过。DAgger 和 PPO 的实际用量均为 0，候选排序没有使用独立短测结果。

真实实验 38.41 分钟、3,618 决策。课程累计真实 DAgger 64 决策、PPO 128 决策。源码和部署权重完成保护核对。详见 [P3_0_ANALYSIS.md](P3_0_ANALYSIS.md) 和 [HUMAN_DEMO_GUIDE.md](HUMAN_DEMO_GUIDE.md)，日志及产物在 \`runs/p3-0-1796561944836/\`。

## P3.1 · BC 与混合学习的真实效果对照

复现了水平视角反复回正。历史 50 步的网络排序与零效果执行一致。本轮实机捕获 54 步同类状态，完整动作掩码逐位不变，向量和图像持续变化，教师给出向下挖掘。执行纠正后观察到 dig1。384 步真实 DAgger 中有 321 步由学生执行。显式保留 469 条原示范，聚合为 853 条。PPO 从 DAgger 初始化，完成 768 步、8 个结束回合、11 次策略更新。

补样 BC 新增 101 条示范片段，包含已验证的装备肉和进食样本。单轮真实混合学习已执行。开发评估选中 **DAgger**，1/4 有里程碑，1/4 完成，共 0 根原木。选定后在全新的地图上完成了 4 次短测，其中 0 次出现里程碑，0 次完成任务。 推荐保留 `runs/p3-1-1796564562293/dagger/bc.pt`。真实墙钟 32.71 分钟。累计 DAgger 448 步，PPO 896 步／8 个结束回合。正式权重哈希已核对。报告见 [P3_1_ANALYSIS.md](P3_1_ANALYSIS.md)，回放和训练记录在 `runs/p3-1-1796564562293/`。

## P3.2 · 跨地图 DAgger 与混合 PPO

同权重零效果动作掩码短测使水平回正从 112 次降为 0 次，无效重复从 86.1% 降为 54.7%，未增加两张诊断地图的技能里程碑。新掩码纳入本轮候选，训练与推理共用掩码。

本轮跨 6 张训练地图采集 672 步 DAgger，494 步由学生执行，保留 853 条历史样本及 445 条去重后的新标签。混合 PPO 用 3e-5 学习率，覆盖采木、合成、庇护，实际 2,304 步、35 次策略更新、10 个环境结束回合。固定开发地图上的技能进展退化。开发选择 **P3.2 DAgger**，权重 `runs/p3-2-1796567629077/dagger/bc.pt`。P3.2 DAgger 只在 1/3 张新地图有实际技能进展，建议用该权重做短窗口的综合任务适配，保留当前回退点。

真实阶段用时 47.16 分钟，课程累计真实 DAgger 1,120 决策，PPO 3,200 决策／18 个环境结束回合。单测 57 通过、1 个可选接口跳过。部署、历史权重与官方文件通过保护核验。详见 [P3_2_ANALYSIS.md](P3_2_ANALYSIS.md)，源码差异、配置、回放、阶段权重和审计数据保留于 `runs/p3-2-1796567629077/`。

## P3.3 · 综合生存与混合学习稳定性

P3.2 DAgger 的综合基线中，2031 为 7,240 刻、2032 为 12,364 刻。两种任务条件在离线固定观测上只改变少量 argmax。真实结果与墙钟删失、库存、技能和回放已单列。

综合 DAgger 实际采样 1,024 步，新保留 783 条，原样保留 1,298 条历史样本。混合 PPO 在 survive_day 采样 2,560 步并做 39 次策略更新，历史 replay BC 系数 0.15。开发选择 P3.3 综合 DAgger，权重 `runs/p3-3-1796575603611/dagger/bc.pt`。独立 action_repeat=1 生存 22,643 游戏刻。

本轮真实环境用时 100.12 分钟。累计真实 DAgger 2,144 步，PPO 5,760 步／21 个环境结束回合。详见 [P3_3_ANALYSIS.md](P3_3_ANALYSIS.md)，权重、诊断和回放在 `runs/p3-3-1796575603611/`。正式部署权重通过 SHA256 校验。全量单测 57 通过、1 个可选接口跳过。
