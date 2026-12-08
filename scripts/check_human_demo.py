"""Check the format and provenance of an archived human demonstration."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from mc_rl.features import vector_size
from mc_rl.macros import MACROS
from survive_day.constants import EVAL_SEEDS


def inspect_demo(directory):
    metadata = json.loads((directory / "episode.json").read_text(encoding="utf8"))
    if metadata.get("status") == "in_progress":
        raise ValueError("请先在采集窗口点击「保存并结束」。")
    seed = metadata["seed"]
    if type(seed) is not int or seed in EVAL_SEEDS:
        raise ValueError("轨迹使用了无效或正式评测种子。")
    environment = metadata.get("environment")
    if metadata.get("source") != "human_pending_ta" or environment not in {"minerl", "mock"}:
        raise ValueError("轨迹缺少可识别的人工来源或环境标记。")
    if metadata.get("macros") != list(MACROS) or metadata.get("action_repeat") != 8:
        raise ValueError("动作表或动作重复设置与项目不一致。")
    with (directory / "steps.jsonl").open(encoding="utf8") as log:
        steps = [json.loads(line) for line in log if line.strip()]
    n = len(steps)
    if not n:
        raise ValueError("本局没有保存任何动作。")
    if metadata["row_start"] != 0 or metadata["row_stop_exclusive"] != n:
        raise ValueError("元数据与逐步日志行数不一致。")

    with np.load(directory / "demo.npz", allow_pickle=False) as data:
        expected = {
            "pov": ((n, 64, 64, 3), np.uint8),
            "vec": ((n, vector_size()), np.float32),
            "mask": ((n, len(MACROS)), np.bool_),
            "labels": ((n,), np.int64),
            "groups": ((n,), np.int64),
        }
        for key, (shape, dtype) in expected.items():
            if data[key].shape != shape or data[key].dtype != dtype:
                raise ValueError(f"{key} 的形状或类型不符合采集格式。")
        labels = data["labels"]
        if not np.isfinite(data["vec"]).all() or not np.all(data["groups"] == seed):
            raise ValueError("状态含非有限值或样本种子不一致。")
        if not np.all((labels >= 0) & (labels < len(MACROS))):
            raise ValueError("存在越界的动作编号。")
        if not data["mask"][np.arange(n), labels].all():
            raise ValueError("存在与采集时动作掩码不一致的标签。")
        for i, (step, label) in enumerate(zip(steps, labels)):
            if step["row"] != i or step["action"] != label or step["macro"] != MACROS[label]:
                raise ValueError(f"日志第 {i + 1} 行与 NPZ 标签不一致。")

    episode = metadata.get("episode") or {}
    return {
        "source": metadata["source"],
        "environment": environment,
        "training_approval": "pending_ta" if environment == "minerl" else "engineering_only",
        "task": metadata["task"],
        "seed": seed,
        "samples": n,
        "status": metadata["status"],
        "collector_truncated": metadata["collector_truncated"],
        "success": episode.get("success"),
        "milestones": episode.get("milestones", {}),
        "actions": dict(Counter(step["macro"] for step in steps)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path)
    args = parser.parse_args()
    try:
        summary = inspect_demo(args.episode_dir)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"验收失败：{error}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
