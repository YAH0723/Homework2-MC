# 第三批 · 每组 100 张新地图

**只运行自己的一组。** 第一批和第二批保留原目录。本包使用 04 版规则教师，自然出生，每人 78 张训练候选图和 22 张验证图。首四局已经计入 100 局。第三批不导入旧局，不改出生点，不训练学生。

[下载 MC-Team03.zip](https://raw.githubusercontent.com/YAH0723/Homework2-MC/main/route3_128/team03/MC-Team03.zip) · [下载 SHA256](https://raw.githubusercontent.com/YAH0723/Homework2-MC/main/route3_128/team03/MC-Team03.zip.sha256) · [全组清单](PLAN.csv) · [资源预筛与替换](PREFLIGHT.md) · [任务配额](QUOTAS.csv)

**收到单组先行包的成员继续用原包原目录，不要重跑。** 同组种子、任务和逐局版本指纹与全量包一致。

## 一次启动

沿用前两批能运行的课程 Linux 或 WSL 环境，Java 8、MineRL、xvfb-run 和原来的 Python 依赖。先结束之前的游戏，保持电脑供电并避免睡眠。建议将下载的两个文件放在 Linux 家目录的空子目录，预留至少 12 GiB。新包不要覆盖旧目录。以下是 B 组示例，其他组换最后一个字母。

```bash
sha256sum -c MC-Team03.zip.sha256 &&
unzip -n MC-Team03.zip &&
cd MC-Team03/team03 &&
bash batch03.sh B
```

|组别|本机命令|训练候选 / 验证|进度及回放|
|---|---|---:|---|
|[A 组任务表](A.csv)|`bash batch03.sh A`|78 / 22|results/A/PROGRESS.html|
|[B 组任务表](B.csv)|`bash batch03.sh B`|78 / 22|results/B/PROGRESS.html|
|[C 组任务表](C.csv)|`bash batch03.sh C`|78 / 22|results/C/PROGRESS.html|

使用 Git 仓库的同学进入干净副本 `route3_128/team03` 后直接运行表中命令。不要运行父目录的 batch01.sh，也不用重复执行资源预筛。Windows 上在 WSL 同目录用 `explorer.exe .` 打开文件夹，再双击本组 PROGRESS.html。每 5 秒刷新，展示最新画面、背包、生命、饥饿、游戏刻和教师动作。每局核验完成后才出现回放，可点里程碑或停滞标记跳转。

## 续采与交回

- 仅检查环境外的源码与清单可执行 `bash batch03.sh B check`。离线测试用 `bash batch03.sh B test`。先看首四局可用 `bash batch03.sh B pilot`，随后直接执行 `bash batch03.sh B` 跑完剩余局。
- 在队列所在目录执行 `touch results/B/STOP_AFTER_MAP` 可在当前局结束后暂停。进程退出后把这个文件改名，再执行原命令。遇到技术中断也用原目录、原命令恢复。已核验的成功和失败局都会跳过。未完成的局会从出生重录，中断记录单独归档到 interrupted。不要改种子、版本清单或原片。
- 完成后自动重新做 100 局深度核验。需要手动复核时执行 `bash batch03.sh B verify`。通过后执行 `bash batch03.sh B pack`，每 25 局一份独立 TAR，交回 4 个 TAR 及各自的 .sha256。校验命令为 `cd results && sha256sum -c Team03-B-*.tar.sha256`。没有网络上传步骤，原片请走组内交接，不要提交本机日志、环境或个人路径到公开仓库。
- 组内汇总以批次、机器、局号、任务、种子、split 和教师版本为准。四个 TAR 顶层目录相同，含相同的全组 jobs / version / progress 及各自的 25 局原片。核对各分片后汇总，禁止按任务得分挑局重跑。verified 是记录完整，valid 是任务达标，二者均不直接保证训练质量。
- 预筛只检查出生附近的基本条件。实际重开的位置和猎物可能变化，裸露石面也不能保证采到煤。若多次发生同一技术中断，保留原目录，提交组别、局号、种子、版本及 run.log 末尾。不要直接修改教师。
