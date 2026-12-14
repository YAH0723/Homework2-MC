"""Offline regression on the old 85236 log. No calls to a game."""
from collections import Counter
from pathlib import Path
import json
from mc_rl.expert import Expert
from mc_rl.features import EpisodeMemory, vectorize
from mc_rl.macros import MACRO_INDEX, action_mask
from mc_rl.tasks import TaskTracker, TASK_INDEX, get_task
import numpy as np

root = Path(__file__).parent
path = next(Path("runs/route3-daylight-01/attempt-1").glob("000*/trace.jsonl"))
rows = [json.loads(line) for line in path.read_text().splitlines()]

def replay():
    counts = Counter()
    examples = []
    task = get_task("survive_day")
    for i,row in enumerate(rows):
        if row["audit"]["day_reason"] != "return_to_table":
            continue
        s = row["before"]
        expert = Expert()
        expert.reset(task)
        mem = EpisodeMemory()
        mem.ticks, mem.decisions = int(s["ticks"]), i
        mem.last_macro = rows[i-1]["executed"]
        tracker = TaskTracker(task)
        tracker.start(s, mem)
        tracker.prev = rows[i-1]["before"]
        tracker.events["table_placed"] = 1
        # Old archives retained only a subset of the teacher sensors. No made-up grid.
        action = expert.act(s, {"ray":row["audit"]["ray"]}, mem, tracker)
        assert action_mask(s)[MACRO_INDEX[action]]
        branch = expert.day_reason
        counts[branch] += 1
        if i in (283,293,924):
            examples.append(dict(row=i, tick=s["ticks"], planks=s["planks"], stick=s["stick"],
                                 old=row["executed"], new_reason=branch, new_proposal=action))
    assert counts == {"tool_materials":8, "rebuild_table":632}, counts
    print("Old states only, independent re-evaluation, incomplete teacher sensors.")
    print("Do not interpret the following as a continuous new trajectory.")
    print(counts, examples)

def sensitivity():
    # Test the effect of a remembered table on proposed actions, holding all observed
    # values including pixels fixed. This is a counterfactual, not a new sample.
    s = rows[293]["before"]
    task = get_task("survive_day")
    def decide(offset):
        obs = dict(s,table_offset=offset)
        np.testing.assert_array_equal(vectorize(obs,TASK_INDEX['survive_day']),
                                      vectorize(s,TASK_INDEX['survive_day']))
        np.testing.assert_array_equal(action_mask(s), action_mask(obs))
        teacher = Expert()
        teacher.reset(task)
        mem = EpisodeMemory()
        mem.ticks = int(obs["ticks"])
        tracker = TaskTracker(task)
        tracker.start(obs,mem)
        tracker.events["table_placed"]=1
        return teacher.act(obs,{},mem,tracker)
    print("Same student vector + mask, only vary table memory in row 293:",
          {str(p):decide(p) for p in ((6,0,0), (-6,0,0), (40,0,0))})

if __name__=="__main__":
    replay()
    sensitivity()
