from collections import Counter
import json
from math import hypot, isfinite
from pathlib import Path
from statistics import median

r=Path(__file__).resolve().parent
folder=r/"official-interface"
log=folder/"low-level.jsonl"
if not log.exists():
    raise SystemExit(0)

def wrap(angle):
    return (angle+180)%360-180

turn=[]
startup_turn=None
pitch_groups=[]
chop=[]
examples=[]
pulses=Counter()
groups=0
night_macros=Counter()
night_covered=night_ticks=0
first=None
group=[]
start=None
last=None

def analyze(group,start):
    global startup_turn
    if not group:
        return
    macro=group[0]["macro"]
    if len(group)==8 and macro.startswith("turn_") and start is None:
        desired=sum(x["emitted"]["camera"][1] for x in group[1:])
        moved=wrap(group[-1]["actual"]["yaw"]-group[0]["actual"]["yaw"])
        startup_turn=dict(observed_slots=7,expected_yaw=desired,observed_yaw=moved,error=abs(wrap(moved-desired)))
    if start is not None and len(group)==8 and macro in ("look_up","look_down","look_level"):
        desired=sum(x["emitted"]["camera"][0] for x in group)
        moved=group[-1]["actual"]["pitch"]-start["actual"]["pitch"]
        pitch_groups.append(dict(macro=macro,expected_pitch=desired,observed_pitch=moved,error=abs(moved-desired)))
    if len(group)==8 and macro.startswith("turn_") and start is not None:
        desired=sum(x["emitted"]["camera"][1] for x in group)
        moved=wrap(group[-1]["actual"]["yaw"]-start["actual"]["yaw"])
        error=abs(wrap(moved-desired))
        if isfinite(error):
            turn.append(error)
            if len(examples)<6:
                examples.append(dict(macro=macro,first_tick=group[0]["tick"],expected_yaw=desired,observed_yaw=moved,error=error))
    if len(group)==48 and macro=="chop":
        chop.append(sum(bool(x["emitted"].get("attack")) for x in group))

with log.open(encoding="utf-8") as src:
    for line in src:
        row=json.loads(line)
        if first is None:
            first=row["actual"]
        if row["tick"]>=12000:
            night_ticks+=1
            night_covered+=row["actual"]["sky"]==0
            if row["slot"]==1:
                night_macros[row["macro"]]+=1
        for key in ("craft","equip","place","nearbyCraft","nearbySmelt"):
            pulses[key]+=key in row["emitted"]
        if row["slot"]==1:
            analyze(group,start)
            group=[]
            start=last
            groups+=1
        group.append(row)
        last=row
analyze(group,start)
report=dict(macros=groups,complete_turn_groups=len(turn),yaw_error_median=median(turn) if turn else None,
            yaw_error_max=max(turn,default=None),turn_examples=examples,startup_turn=startup_turn,pitch_groups=pitch_groups,
            complete_chop_groups=len(chop),
            chop_attack_pulse_counts=Counter(chop),actual_high_level_pulses=pulses,
            night_macro_counts=night_macros,night_covered_ticks=night_covered,night_ticks=night_ticks,
            net_displacement_xz=hypot(last["actual"]["x"]-first["x"],last["actual"]["z"]-first["z"]),
            final_sealed=last["actual"]["sealed"])
(folder/"motion-audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
print(json.dumps(report))
