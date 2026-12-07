from collections import Counter
import json
from math import hypot
from pathlib import Path

ROOT=Path(__file__).resolve().parent

PROGRESS={
    "wood":{"log1","log3"},
    "craft":{"planks","stick","table","placed"},
    "shelter":{"dig1","dig2","dig3","sealed","stay"},
    "hunt":{"meat1"},
}
MOTION={"forward","forward_jump","sprint_jump","back"}


def summarize(path,row):
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    actions=Counter(a["executed"] for a in rows)
    positives=[a for a in rows if PROGRESS[row["task"]].intersection(a["newly"])]
    before_first=rows[:positives[0]["decision"]] if positives else rows
    before_seal=[a for a in rows if "sealed" in a["newly"]]
    prefix=rows[:before_seal[0]["decision"]] if row["task"]=="shelter" and before_seal else before_first
    before_hist=Counter(a["executed"] for a in prefix)
    had_moves=any(a["executed"] in MOTION and hypot(a["after"]["x"]-a["before"]["x"],
                   a["after"]["z"]-a["before"]["z"])>=.35 for a in prefix)
    had_alignment=any(a["executed"].startswith(("turn_","look_")) and
                      (a["after"]["yaw"]!=a["before"]["yaw"] or a["after"]["pitch"]!=a["before"]["pitch"])
                      for a in prefix)
    qualifies=bool(positives and len(before_hist)>1 and (
        had_moves or had_alignment or set(row["milestones"]).intersection({"sealed","placed","table"})))
    long_run=length=0
    prev=None
    for a in rows:
        label=a["executed"]
        length=length+1 if label==prev else 1
        long_run=max(long_run,length)
        prev=label
    return dict(task=row["task"],seed=row["seed"],score=row["score"], success=row["goal_met"],
                decisions=row["decisions"],milestones=row["milestones"],action_histogram=actions,
                first_progress=None if not positives else positives[0]["decision"],
                movement_before_progress=had_moves,orientation_before_progress=had_alignment,
                action_histogram_through_progress=before_hist, qualifies=qualifies,
                longest_identical_action=long_run, executed_disagreements=row["invalid"])


def main():
    phase=ROOT/"student-locked"
    completed=json.loads((phase/"summary.json").read_text())
    metrics={name:summarize(phase/name/"trace.jsonl",row) for name,row in completed["attempts"].items()}
    selected=[row for name,row in metrics.items() if name.startswith("selected-")]
    counts=Counter(row["task"] for row in selected if row["qualifies"])
    qualifying_worlds=set(row["seed"] for row in selected if row["qualifies"])
    repeated=sorted(label for label,count in counts.items() if count>=2)
    opened=len(qualifying_worlds)>=2 and bool(repeated)
    val=dict(open_mixed=opened,repeated_skills=repeated, qualifying_worlds=sorted(qualifying_worlds),
             rules="At least two held-out worlds with actual milestones preceded by different actions and real motion/orientation, including repeatability on at least one skill.",
             attempts=metrics, selected_positive=sum(bool(x["first_progress"]) for x in selected),
             selected_complete=sum(x["success"] for x in selected))
    edit_target = ROOT/"locked-gate.tmp"
    edit_target.write_text(json.dumps(val,ensure_ascii=False,indent=2)+"\n")
    edit_target.replace(ROOT/"locked-gate.json")
    for name,row in metrics.items():
        print(name,row["decisions"],row["milestones"],dict(row["action_histogram"]),row["qualifies"])
    print("OPEN_MIXED",opened,repeated,",".join(map(str,qualifying_worlds)))


if __name__=="__main__":
    main()

