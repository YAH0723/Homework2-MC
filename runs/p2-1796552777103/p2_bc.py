import argparse
from collections import Counter
from math import hypot
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from mc_rl.features import task_of_vectors
from mc_rl.imitation import load_demos, train_bc
from mc_rl.macros import MACROS, NUM_MACROS
from mc_rl.models import load_checkpoint, save_checkpoint, to_tensors
from mc_rl.tasks import TASKS
from survive_day.constants import EVAL_SEEDS

ROOT = Path(__file__).resolve().parent
V0 = Path("runs/stage2-route3-reviewed-1796551697216/minerl")


def class_counts(values):
    counts = np.bincount(values, minlength=NUM_MACROS)
    return {name: {"n": int(n), "pct": round(100 * int(n) / max(len(values), 1), 3)}
            for name, n in zip(MACROS, counts)}


def describe(dataset):
    rows = len(dataset["labels"])
    return {"rows": rows, "groups": {int(k): v for k, v in Counter(dataset["groups"].tolist()).items()},
            "tasks": {TASKS[i].name: n for i, n in Counter(task_of_vectors(dataset["vec"]).tolist()).items()},
            "classes": class_counts(dataset["labels"]),
            "turns": sum(int(n) for action, n in zip(MACROS, np.bincount(dataset["labels"], minlength=NUM_MACROS))
                         if action.startswith("turn_")),
            "illegal_labels": int(np.count_nonzero(~dataset["mask"][np.arange(rows), dataset["labels"]]))}


def candidate_paths():
    selected, excluded = [], []
    for path in sorted(ROOT.glob("teacher-*/**/demo.npz")):
        report = json.loads(path.with_name("result.json").read_text(encoding="utf-8"))
        row = {"path": str(path.relative_to(ROOT)), "task": report["task"], "seed": report["seed"],
               "decisions": report["decisions"], "milestones": report["milestones"]}
        if report["died"]:
            excluded.append({**row, "reason": "death"})
        elif not report["goal_met"]:
            excluded.append({**row, "reason": "skill criterion not reached"})
        else:
            selected.append(row)
    return selected, excluded


def filter_oscillating_pairs(path, witness_steps=None):
    data = load_demos([path])
    rows = [json.loads(line) for line in path.with_name("trace.jsonl").read_text(encoding="utf-8").splitlines()]
    accepted = [row for row in rows if row["selected"] == row["executed"]]
    assert len(accepted) == len(data["labels"])
    undo = set()
    for i in range(1, len(accepted)):
        left, right = accepted[i - 1:i + 1]
        if right["decision"] - left["decision"] != 1 or i - 1 in undo:
            continue
        if not all(row["executed"].startswith("turn_") and not row["newly"] for row in (left, right)):
            continue
        earlier, later = left["before"], right["after"]
        yaw_change = (later["yaw"] - earlier["yaw"] + 180) % 360 - 180
        displacement = hypot(later["x"] - earlier["x"], later["z"] - earlier["z"])
        if abs(yaw_change) < 1.0 and displacement < .15:
            undo.update((i - 1, i))
    blocked = {i for i, row in enumerate(accepted)
               if row["executed"] == "attack" and (row["ray"] or {}).get("hit") == "block"}
    keep = np.ones(len(data["labels"]), dtype=bool)
    keep[list(undo | blocked)] = False
    removed = {"removed_opposite_turn_decisions": [accepted[i]["decision"] for i in sorted(undo)],
               "removed_blocked_attack_decisions": [accepted[i]["decision"] for i in sorted(blocked)]}
    if witness_steps is not None:
        keep &= np.array([witness_steps[0] <= row["decision"] <= witness_steps[1] for row in accepted])
    return {key: value[keep] for key, value in data.items()}, removed


@torch.no_grad()
def predictions(model, data, idx):
    model.eval()
    chunks = []
    for start in range(0, len(idx), 256):
        batch = idx[start:start+256]
        logits, _ = model(to_tensors({k: data[k][batch] for k in ("vec", "pov", "mask")}, "cpu"))
        chunks.append(logits.argmax(-1).numpy())
    return np.concatenate(chunks)


def metrics(model, data):
    labels = data["labels"]
    val_idx = np.flatnonzero(data["groups"] % 20 == 1)
    pred = predictions(model, data, val_idx)
    actual = labels[val_idx]
    counts = np.bincount(labels, minlength=NUM_MACROS)
    train_counts = np.bincount(labels[data["groups"] % 20 != 1], minlength=NUM_MACROS)
    rare = counts[actual] < .02 * len(labels)
    rows = {}
    for i, name in enumerate(MACROS):
        subset = actual == i
        hits = int(np.count_nonzero((pred == actual) & subset))
        n = int(subset.sum())
        rows[name] = {"train_n": int(train_counts[i]), "val_n": n, "correct": hits,
                      "acc": hits / n if n else None,
                      "rare": bool(counts[i] and counts[i] < .02 * len(labels))}
    correct = pred == actual
    rare_n = int(rare.sum())
    rare_hits = int(np.count_nonzero(correct & rare))
    return {"val_n": len(actual), "val_correct": int(correct.sum()), "val_acc": float(correct.mean()),
            "rare_n": rare_n, "rare_correct": rare_hits, "rare_acc": rare_hits / rare_n if rare_n else None,
            "classes": rows}


def write(name, data):
    (ROOT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(mode):
    torch.set_num_threads(1)
    base = load_checkpoint(V0 / "bc/bc.pt")[0]
    seed_paths = [V0 / "demo_1002/demo.npz", V0 / "demo_1001/demo.npz"]
    dagger_paths = [V0 / "dagger/dagger_00.npz"]
    old = load_demos(seed_paths)
    augmented_v0 = load_demos(seed_paths + dagger_paths)
    audit = {"v0_by_file": {str(path.relative_to(V0)): describe(load_demos([path]))
                            for path in seed_paths + dagger_paths},
             "v0_demo": describe(old), "v0_augmented": describe(augmented_v0),
             "v0_bc_on_v0": metrics(base, old),
             "v0_dagger_on_augmented": metrics(load_checkpoint(V0 / "dagger/bc.pt")[0], augmented_v0)}
    if not (ROOT / "v0-data-audit.json").exists():
        write("v0-data-audit.json", audit)
    if mode == "v0":
        for name in ("v0_bc_on_v0", "v0_dagger_on_augmented"):
            row = audit[name]
            print(name, {k: v for k, v in row.items() if k != "classes"},
                  "rare", {k: v for k, v in row["classes"].items() if v["rare"] and v["val_n"]})
        return

    def collect_extra(mode, limit):
        used = sum(json.loads(p.read_text())["runtime_s"] for p in ROOT.glob("*/summary.json"))
        cap = min(limit, int(3460 - used - 680))
        if cap < 100:
            return
        print("REAL_STAGE", mode, cap, flush=True)
        with (ROOT / f"{mode}.log").open("w") as log:
            code = subprocess.run(["timeout", "--signal=INT", "--kill-after=20s", f"{cap}s", "xvfb-run", "-a",
                                   sys.executable, "-u", str(ROOT / "p2_trials.py"), mode],
                                  stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        print(mode, "EXIT", code, flush=True)

    selected, excluded = candidate_paths()
    foundation = {"wood", "craft", "tools"}
    validation_foundation = {item["task"] for item in selected if item["seed"] % 20 == 1} & foundation
    if len(validation_foundation) < 2:
        collect_extra("teacher-val-extra", 310)
        selected, excluded = candidate_paths()
    if not any(item["task"] == "eat" and item["seed"] % 20 != 1 for item in selected):
        collect_extra("teacher-eat-recheck", 260)
        selected, excluded = candidate_paths()
    supported = {item["task"] for item in selected if item["seed"] % 20 == 1}
    for task in sorted(foundation - supported):
        for item in list(excluded):
            if item["task"] != task or item["seed"] % 20 != 1 or item["reason"] == "death":
                continue
            trace = [json.loads(line) for line in (ROOT / item["path"]).with_name("trace.jsonl")
                     .read_text(encoding="utf-8").splitlines()]
            witnessed = [row["decision"] for row in trace if set(row["newly"]) & {"log1", "log3", "table", "placed", "sword", "pickaxe"}]
            if witnessed:
                mark = witnessed[-1]
                selected.append({**item, "witness_steps": [max(1, mark - 19), mark],
                                 "inclusion": "validated milestone window from an incomplete held-out attempt"})
                excluded.remove(item)
                break
    paths = [ROOT / item["path"] for item in selected]
    assert paths, "No qualifying new demonstrations"
    parts = []
    by_file = {}
    for item, path in zip(selected, paths):
        dataset, removed = filter_oscillating_pairs(path, item.get("witness_steps"))
        item.update(removed)
        by_file[item["path"]] = describe(dataset)
        parts.append(dataset)
    data = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    stats = describe(data)
    assert stats["rows"] <= 4000 and stats["illegal_labels"] == 0
    assert not set(stats["groups"]).intersection(EVAL_SEEDS)
    write("p2-dataset.json", {"included": selected, "excluded": excluded, "distribution": stats,
                             "by_file": by_file})
    started = monotonic()
    trained, history = train_bc(data, arch="cnn", batch_size=64, epochs=6, seed=23, device="cpu")
    best = [x for x in history if x.get("best")][-1]
    folder = ROOT / "bc"
    folder.mkdir()
    save_checkpoint(folder / "bc.pt", trained, {"stage": "P2_BC", "epoch": best["epoch"],
                                               "samples": stats["rows"], "seeds": sorted(stats["groups"])})
    report = {"seconds": round(monotonic() - started, 3), "history": history, "best_epoch": best["epoch"],
              "v0_on_p2_validation": metrics(base, data), "v1_on_p2_validation": metrics(trained, data),
              "v1_on_v0_validation_diagnostic": metrics(trained, old)}
    write("p2-bc-comparison.json", report)
    for name in ("v0_on_p2_validation", "v1_on_p2_validation"):
        print(name, {k: v for k, v in report[name].items() if k != "classes"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("v0", "fit"))
    main(cli.parse_args().mode)

