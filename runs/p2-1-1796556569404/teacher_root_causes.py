from pathlib import Path
import json, collections, math

root=Path(__file__).resolve().parent
log=root/"teacher-base.log\r"
if log.exists() and not (root/"teacher-base.log").exists():
    log.rename(root/"teacher-base.log")

prior=Path("runs/p2-1796552777103")
old_table=[json.loads(x) for x in (prior/"teacher-val/eat-1241/trace.jsonl").read_text().splitlines()]
old_eat=[json.loads(x) for x in (prior/"teacher-eat-recheck/eat-1203/trace.jsonl").read_text().splitlines()]
a=[x for x in old_eat if x["selected"]=="sprint_jump"]
moved=lambda x: math.hypot(x["after"]["x"]-x["before"]["x"],x["after"]["z"]-x["before"]["z"])
target={
    "p2_workbench": {
        "placed_and_confirmed_milestones": [(x["decision"],x["before"]["crafting_table"],x["after"]["crafting_table"])
                                           for x in old_table if x["executed"]=="place_table"],
        "successfully_crafted_pickaxe_at":[x["decision"] for x in old_table
                                          if x["after"]["wooden_pickaxe"]>x["before"]["wooden_pickaxe"]],
        "reacquired_table_by_chopping_at":[x["decision"] for x in old_table
            if x["executed"]=="chop" and x["after"]["crafting_table"]>x["before"]["crafting_table"]],
        "failed_wooden_sword_attempts":sum(x["executed"]=="craft_sword" and
              x["after"]["wooden_sword"]==x["before"]["wooden_sword"] for x in old_table),
        "resources_after_final_attempt":{k:old_table[-1]["after"][k] for k in
            ("log","stick","planks","crafting_table","table_near","wooden_pickaxe","wooden_sword")},
    },
    "p2_eating": {
        "sprint_macros":len(a),
        "sprint_with_under_0_05_blocks":sum(moved(x)<.05 for x in a),
        "horizontal_blocks_during_sprint":round(sum(moved(x) for x in a),3),
        "final_stuck":old_eat[-1]["before"]["stuck"],
        "sword_made_at":[x["decision"] for x in old_eat if x["executed"]=="craft_sword"],
        "sword_equipped_at":[x["decision"] for x in old_eat if x["executed"]=="equip_sword"],
        "attacks":[[x["decision"],x["ray"]] for x in old_eat if x["executed"]=="attack"],
        "meat_drops_first_pickup":[[x["decision"],x["tick"]] for x in old_eat if "meat1" in x["newly"]],
        "hunger_and_saturation":[list(x) for x in sorted({(x["after"]["food"],x["after"]["saturation"]) for x in a})],
    }
}
new_file=root/"teacher-eat/eat-1203/trace.jsonl"
if (new_file.parent/"result.json").exists():
    rows=[json.loads(x) for x in new_file.read_text().splitlines()]
    loops=[x for x in rows if x["decision"]>=227 and x["selected"] in ("turn_left_big","turn_right_big")]
    target["p2_1_sprint_first_fix"]={
        "saturation_transitions":[[x["decision"],x["tick"],x["before"]["saturation"],x["after"]["saturation"]]
            for x in rows if x["before"]["saturation"]!=x["after"]["saturation"]],
        "opposite_turns_and_position":[[x["decision"],x["before"]["yaw"],x["after"]["yaw"],
              round(x["after"]["x"],3),round(x["after"]["z"],3)] for x in loops],
    }
(root/"teacher-root-causes.json").write_text(json.dumps(target,indent=2)+"\n")
print(json.dumps(target,ensure_ascii=False,separators=(",",":")))

