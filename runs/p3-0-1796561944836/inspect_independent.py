import json
from collections import Counter
from math import hypot
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parent
stats={}
for stage in ("student-locked","mixed-compare"):
    folder=ROOT/stage
    summary=folder/"summary.json"
    if not summary.exists():
        continue
    for key,outcome in json.loads(summary.read_text())["attempts"].items():
        trace=[json.loads(s) for s in (folder/key/"trace.jsonl").read_text().splitlines()]
        first=trace[0]["before"]
        movements=[hypot(r["after"]["x"]-r["before"]["x"],r["after"]["z"]-r["before"]["z"]) for r in trace]
        turns=[abs((r["after"]["yaw"]-r["before"]["yaw"]+180)%360-180) for r in trace]
        counts=Counter(row["executed"] for row in trace)
        top,top_n=counts.most_common(1)[0]
        best_probs=[]
        gaps=[]
        for row in trace:
            cases=row["events"][0][1]
            best_probs.append(cases[0][1])
            gaps.append(cases[0][2]-cases[1][2])
        rise=max((r["after"]["log"] for r in trace),default=0)
        log_chops=sum(r["selected"]=="chop" and r["after"]["log"]>r["before"]["log"] for r in trace)
        long_streak=length=0
        last=None
        for row in trace:
            key_name=row["executed"]
            length=length+1 if key_name==last else 1
            long_streak=max(long_streak,length)
            last=key_name
        stats[f"{stage}/{key}"]=dict(task=outcome["task"],seed=outcome["seed"],
            birth=[round(first[k],3) for k in ("x","y","z")], vehicle_ticks=outcome["survival_steps"],
            decisions=outcome["decisions"], goal=outcome["goal_met"], milestones=outcome["milestones"],
            distinct_actions=len(counts), max_repeat=long_streak, top_action=top,
            top_share=round(top_n/len(trace),4), median_top_probability=round(median(best_probs),4),
            median_logit_margin=round(median(gaps),4), total_travel_blocks=round(sum(movements),3),
            travel_steps=sum(d>=.35 for d in movements), turned_steps=sum(y>=8 for y in turns),
            log_pickup_chops=log_chops, peak_log=rise, actions=counts,
            any_substitution=any(r["selected"]!=r["executed"] for r in trace))
(ROOT/"independent-trace-diagnostics.json").write_text(json.dumps(stats,indent=2,ensure_ascii=False)+"\n")
for name,obs in stats.items():
    print(name,obs["top_action"],obs["top_share"],obs["total_travel_blocks"],obs["milestones"])

