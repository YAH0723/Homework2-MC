"""One bounded acquisition for the two missing real food actions."""
from collections import Counter
import json
from pathlib import Path

import p30_real as real
from compare_bc import describe, load_attempt, save_demo

ROOT=Path(__file__).resolve().parent
base_route=real.open_sprint
heading=None
kicks=0
last_pos=None
blocked=0
yaw_changes={"turn_left":-15,"turn_right":15,"turn_left_big":-60,"turn_right_big":60}


def committed_route(expert,state,priv):
    global heading,kicks,last_pos,blocked
    position=(state["x"],state["z"])
    if heading is not None:
        align=expert._turn_towards(state,heading)
        if align:
            return align
        if last_pos is not None:
            stayed=real.math.hypot(position[0]-last_pos[0],position[1]-last_pos[1])<.15
            blocked=blocked+1 if stayed else 0
        last_pos=position
        if kicks<4 and blocked<2:
            kicks+=1
            return "sprint_jump"
    heading=None
    kicks=blocked=0
    last_pos=None
    advice=base_route(expert,state,priv)
    if advice in yaw_changes:
        heading=state["yaw"]+yaw_changes[advice]
    elif advice=="sprint_jump":
        heading=state["yaw"]
        kicks=1
        last_pos=position
    return advice


if __name__=="__main__":
    real.open_sprint=committed_route
    real.execute_round("food-final",[("eat",1203,430,True)],assist_hunger=True)
    episode=ROOT/"food-final/eat-1203/demo.npz"
    data,entries=load_attempt(episode,"food-final")
    keep=[i for i,row in enumerate(entries) if row["witnesses"]]
    if keep:
        save_demo(ROOT/"food-final-fragments.npz",data,keep)
    report=describe(entries,keep)
    report["raw_teacher_rows"]=len(entries)
    (ROOT/"food-final-labels.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print("FOOD_FINAL",len(keep),Counter(e["action"] for e in entries),flush=True)

