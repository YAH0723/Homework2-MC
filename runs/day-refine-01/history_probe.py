"""Descriptive nearest-neighbour label agreement only. No weights or games."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from mc_rl.features import EpisodeMemory, vectorize
from mc_rl.macros import MACRO_INDEX, action_mask
from mc_rl.tasks import TASK_INDEX

# One pre-existing native episode per map. No test map or current run.
episodes = ["route3-native-01/pilot", "route3-native-01/pickup", "route3-day-01/attempt-1",
            "route3-native-01/after", "teacher-table-01/run"]


def samples(root):
    directory, = (Path("runs") / root).glob("0*-survive_day-*")
    job = json.loads((directory / "job.json").read_text())
    assert job["split"] in ("train", "dev") and job["task"] == "survive_day"
    memory = EpisodeMemory()
    rows = list(map(json.loads, (directory / "trace.jsonl").read_text().splitlines()))
    memory.observe(rows[0]["before"])
    previous = np.zeros(33, np.float32)
    with np.load(directory / "replays/teacher.npz") as f:
        frames = f["frames"]
    for i, row in enumerate(rows):
        b, a, name = row["before"], row["after"], row["executed"]
        if b["ticks"] >= 9000:
            break
        state = dict(b, stuck=memory.stuck, table_offset=memory.table_offset(b),
                     table_near=float(memory.table_near(b)))
        y = MACRO_INDEX[name]
        if row["legal"] and name not in ("noop","sneak") and i >= 1:
            vec = vectorize(state, TASK_INDEX["survive_day"])
            rgb = frames[i-1:i+1].reshape(2,8,16,8,16,3).mean(axis=(2,4)).reshape(2,-1)/255.
            valid = action_mask(state)[:33].copy()
            if b["pitch"] == 0:
                valid[MACRO_INDEX["look_level"]] = False
            if valid[y]:
                yield (job["seed"], job["split"], vec, rgb[1], rgb[0], previous, y, valid)
        if name == "place_table" and a["crafting_table"] < b["crafting_table"]:
            memory.place_table(b)
        memory.observe(a, previous=b, macro=name)
        previous = np.eye(33, dtype=np.float32)[y]


seed, split, vec, rgb, last, action, labels, mask = map(np.stack, zip(*[x for e in episodes for x in samples(e)]))
train, dev = split == 'train', split == 'dev'
assert not set(seed[train]).intersection(seed[dev])
print("eligible rows",Counter(seed), "train",sum(train), "dev",sum(dev))
print("train action types",len(set(labels[train])), "dev types",len(set(labels[dev])),
      "dev covered",sum(np.isin(labels[dev],labels[train])))
def mse(x):
    return np.square(x[dev,None,:]-x[train,:]).mean(axis=2)

static = mse(vec[:,:67]) + mse(rgb)
current = mse(vec) + mse(rgb)
repeat = labels[dev] == action[dev].argmax(axis=1)
print("repeat / switch",np.sum(repeat),np.sum(~repeat))
for name, dist in (("single67",static),("single71",current),
                   ("previous_action",current+mse(action)),
                   ("two_frames",current+mse(last)),
                   ("both",current+mse(action)+mse(last))):
    dist[~mask[dev][:,labels[train]]] = np.inf
    assert np.isfinite(dist.min(axis=1)).all()
    correct = labels[train][dist.argmin(axis=1)] == labels[dev]
    print(name, "repeat/switch", int(sum(correct[repeat])), int(sum(correct[~repeat])), "correct",int(sum(correct)), "accuracy",round(float(correct.mean()),4),
          "mean_class_recall",round(float(np.mean([correct[labels[dev]==k].mean() for k in set(labels[dev])])),4),
          "correct_by_map", {int(k):int(sum(correct[seed[dev]==k])) for k in set(seed[dev])})
