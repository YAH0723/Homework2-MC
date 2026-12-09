"""Offline handoff checks. No Minecraft, training or network required."""
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
P3 = RUNS / "p3-4-1796629944324"
P4 = RUNS / "p4-final-1796635720000"
BASE = ROOT / "results/public_baselines_ar1_4483053"
SEEDS = {11, 23, 47, 83, 149, 211, 307, 401, 503, 607}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok, what):
    if not ok:
        raise ValueError(str(what))


def main():
    digest = "0a50dd42398f7e3c3c42f5e5c878729a6595eb32d9f12cc9a6bf9d12d015fd34"
    for path in [P3 / "ppo/checkpoints/step-2048.pt", P4 / "frozen/weights/policy.pt"]:
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, path)
    for path in [P4 / "results/policy.json"] + [BASE / (n + ".json") for n in
                                                ("noop", "daytime", "random_macro")]:
        report = read(path)
        rows = report["episodes"]
        require(len(rows) == 10 and {r["seed"] for r in rows} == SEEDS, path)
        protocol = read(P4 / "frozen-config.json")["protocol"] if path.stem == "policy" else report
        require(report["pov_size"] in (64, [64, 64]) and protocol["action_repeat"] == 1, path)
        ticks = [r["survival_steps"] for r in rows]
        wins = [r["survival_steps"] >= 23800 and r["life"] > 0 and r.get("alive", True) for r in rows]
        require(wins == [r["completed_day"] for r in rows], path)
        print(path.stem, "median", statistics.median(ticks), "mean", statistics.mean(ticks),
              "completed", sum(wins))
    with np.load(P3 / "dagger/aggregated.npz", allow_pickle=False) as data:
        labels, mask, groups = (data[k] for k in ("labels", "mask", "groups"))
        require(data["pov"].shape == (2840, 64, 64, 3) and data["vec"].shape == (2840, 67), "inputs")
        require(mask.shape == (2840, 33) and labels.shape == groups.shape == (2840,), "shape")
        require((labels >= 0).all() and mask[np.arange(len(labels)), labels].all(), "invalid labels")
        require(len(set(groups)) == 27 and SEEDS.isdisjoint(groups), "training worlds")
    audits = read(RUNS / "p5-r0-audit-20261208/teacher.json")["audits"]
    require(len(audits) == 44, "teacher index")
    for row in audits:
        trace = RUNS / row["path"]
        require(row["seed"] not in SEEDS, trace)
        for file in (trace, trace.parent / "demo.npz", trace.parent / "result.json",
                     trace.parent / "replays/trajectory.html"):
            require(file.is_file() and file.stat().st_size, file)
    print("OK: frozen weights, four reports, aggregate and 44 episode paths")


if __name__ == "__main__":
    main()
