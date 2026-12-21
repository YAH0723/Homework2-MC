# 第三批 · C 组先行包 · 100 局

[下载 MC-Team03-C.zip](https://raw.githubusercontent.com/YAH0723/Homework2-MC/team03-first-c/route3_128/team03-first/MC-Team03-C.zip) · [下载校验文件](https://raw.githubusercontent.com/YAH0723/Homework2-MC/team03-first-c/route3_128/team03-first/MC-Team03-C.zip.sha256) · [100 张正式分工表](https://raw.githubusercontent.com/YAH0723/Homework2-MC/team03-first-c/route3_128/team03-first/C.csv) · [预筛明细](https://raw.githubusercontent.com/YAH0723/Homework2-MC/team03-first-c/route3_128/team03-first/screening.csv)

仅限 C 组。已经真实预筛 155 张图，原计划保留 60 张，补换 40 个位置。全部自然出生，共 78 张训练候选图、22 张验证图。教师 04，128×128，33 个宏动作，重复 8。组清单指纹 0e20fa5315fb。第一局 wood / 991627291。

把 ZIP 和同名 SHA256 放到一个新的 Linux 或 WSL 空目录，激活之前的课程环境，结束其他 Java 游戏，预留 12 GiB，按顺序执行。

```bash
sha256sum -c MC-Team03-C.zip.sha256 &&
unzip -n MC-Team03-C.zip &&
cd MC-Team03-C/team03 &&
bash batch03.sh C
```

在这个目录执行 `explorer.exe .`，打开 `results/C/PROGRESS.html` 看实时画面和回放。已核验失败局计入 100 局。不要覆盖旧目录，不要运行父目录的第一批脚本，不用再预筛。只有预筛合格才能入选，实际开局仍可能不同。

- 暂停用 `touch results/C/STOP_AFTER_MAP`，等待当前局结束。恢复前把暂停文件改名，在原目录重新运行 `bash batch03.sh C`。已核验的成功和失败局会跳过，中断前缀留档。
- 跑完后自动核验，再执行 `bash batch03.sh C pack`。交回 results 中的 4 个 TAR 包及各自的 SHA256，每包 25 局，使用组内渠道传输。
- 全组版本发布后继续使用本包和原目录，本组任务和版本指纹一致，不重跑这 100 局。不训练模型，不按得分换图。
