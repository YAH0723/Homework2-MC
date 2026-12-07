import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
history = root.parent / "p2-1796552777103"
attempts = {}

def read_lines(path):
    return [json.loads(row) for row in path.read_text().splitlines() if row]

def summarize(file):
    rows = read_lines(file)
    actions = Counter(row["selected"] for row in rows)
    primitive = Counter(k for row in rows for step in row["emitted"] for k in step["keys"])
    native_stats = Counter((step.get("native_food_fields", {}).get("food"),
                            step.get("native_food_fields", {}).get("saturation"))
                          for row in rows for step in row["emitted"])
    water_flags = [row["internals"].get("water_escape") for row in rows]
    water_changes = [{"decision": row["decision"], "escaping": water_flags[i],
                      "column": row["water_column"], "air": row["before"]["air"],
                      "xz": [row["before"]["x"],row["before"]["z"]], "yaw": row["before"]["yaw"]}
                     for i, row in enumerate(rows) if i == 0 or water_flags[i] != water_flags[i-1]]
    meat_row = next((i for i, row in enumerate(rows) if row["after"]["meat"] > row["before"]["meat"]), None)
    sprint_steps = [row for row in rows if row["selected"]=="sprint_jump"]
    moves = sum(math.hypot(row["after"]["x"]-row["before"]["x"],row["after"]["z"]-row["before"]["z"])
                for row in sprint_steps)
    result = {
        "decisions":len(rows), "actions":dict(actions), "primitive":dict(primitive),
        "substitutions":sum(row["selected"] != row["executed"] for row in rows),
        "native_food_saturation_counts": [{"food": k[0], "saturation": k[1], "instances": v}
                                         for k, v in native_stats.items()],
        "start":[rows[0]["before"][k] for k in ("x","y","z","yaw")],
        "water_escape_transitions":water_changes,
        "sprint_macro_steps":len(sprint_steps),"sprint_move_distance_blocks":round(moves,3),
        "hunger_labels":[[row["decision"],row["before"]["food"],row["selected"],row["after"]["meat"]]
                         for row in rows if row["selected"] in ("equip_meat","eat")],
        "decisions_with_craft_or_hunt_evidence":[[row["decision"],row["tick"],row["selected"],row["newly"]]
                         for row in rows if row["newly"] or row["selected"].startswith(("craft_","equip_"))],
        "sword_inventory_change":[row["decision"] for row in rows
                                  if row["after"]["wooden_sword"] > row["before"]["wooden_sword"]],
        "meat_first_decision":meat_row+1 if meat_row is not None else None,
        "meat_after_ticks": rows[-1]["tick"]-rows[meat_row]["tick"] if meat_row is not None else None,
        "final_inventory": {k:rows[-1]["after"][k] for k in
                            ("log","planks","stick","crafting_table","wooden_sword","wooden_pickaxe","meat","food","saturation")}
    }
    if rows[0]["events"] and isinstance(rows[0]["events"],dict):
        result["first_action_scores"] = rows[0]["events"]
    return result

for summary_file in sorted(root.glob("*/summary.json")):
    summary = json.loads(summary_file.read_text())
    for file in sorted(summary_file.parent.glob("*/trace.jsonl")):
        result_file = file.parent / "result.json"
        if not result_file.exists():
            continue
        result = json.loads(result_file.read_text())
        sample_file = file.parent / "demo.npz"
        if sample_file.exists():
            with np.load(sample_file) as z:
                result["raw_demo_rows"] = len(z["labels"])
        attempts[str(file.parent.relative_to(root))] = {"result":result,"trace":summarize(file)}
runtime = {f.parent.name: json.loads(f.read_text())["runtime_s"] for f in root.glob("*/summary.json")}
audit = {"round_seconds":runtime,
         "round_seconds_total":round(sum(runtime.values()),2),
         "verified_attempts":len(attempts),
         "real_decisions":sum(x["result"]["decisions"] for x in attempts.values()),
         "new_raw_demonstration_count":sum(x["result"].get("raw_demo_rows",0) for x in attempts.values()),
         "demonstration_count_for_goal_reached":sum(x["result"].get("raw_demo_rows",0) for x in attempts.values()
                                                     if x["result"]["goal_met"]),
         "peak_process_tree_rss_mib": max(x["result"]["peak_tree_rss_mib"] for x in attempts.values()),
         "attempts":attempts,
         "candidate_sha256":hashlib.sha256((root/"bc_balanced_candidate.pt").read_bytes()).hexdigest()}
(root/"real-audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2)+"\n")
print(json.dumps({k:v for k,v in audit.items() if k!="attempts"},ensure_ascii=False))
for folder, sources in attempts.items():
    result, trace = sources["result"], sources["trace"]
    print(folder, result["decisions"], result["goal_met"], result["milestones"], trace["actions"],
          "raw",trace["native_food_saturation_counts"], "sprint",trace["sprint_macro_steps"],
          trace["sprint_move_distance_blocks"], "meat",trace["meat_first_decision"])

