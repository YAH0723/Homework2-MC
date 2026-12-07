import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from mc_rl.imitation import load_demos
from mc_rl.macros import MACROS

ROOT = Path(__file__).resolve().parent
P2 = ROOT.parent/"p2-1796552777103"
P21 = ROOT.parent/"p2-1-1796556569404"
KEYS = ("pov", "vec", "mask", "labels", "groups")
CRAFT = {"craft_planks":"planks", "craft_stick":"stick", "craft_table":"crafting_table",
         "craft_sword":"wooden_sword", "craft_pickaxe":"wooden_pickaxe"}
EQUIP = {"equip_sword":"wooden_sword", "equip_pickaxe":"wooden_pickaxe"}
MOVES = {"forward", "forward_jump", "sprint_jump", "back"}
VIEW = {"look_up", "look_down", "look_level"}
ANIMALS = {"Cow", "Pig", "Sheep", "Chicken", "Rabbit"}


def displacement(row):
    a,b = row["before"],row["after"]
    return math.hypot(b["x"]-a["x"],b["z"]-a["z"])


def yaw_delta(a,b):
    return (b-a+180)%360-180


def witness(row):
    a,b = row["before"],row["after"]
    action = row["executed"]
    milestones = set(row["newly"])
    if action=="chop" and b["log"]>a["log"]:
        return "wood","log_increased"
    if action in CRAFT and b[CRAFT[action]]>a[CRAFT[action]]:
        return ("tools" if action in ("craft_sword","craft_pickaxe") else "craft"),"recipe_output_increased"
    if action=="place_table" and b["crafting_table"]<a["crafting_table"] and b["table_near"]>0:
        return "craft","confirmed_table_placement"
    if action in EQUIP and b["hand"]==EQUIP[action] and b["hand"]!=a["hand"]:
        return "tools","expected_tool_equipped"
    if b["meat"]>a["meat"]:
        return "hunt","meat_increased"
    if action=="equip_meat" and a["hand"]!=b["hand"] and "hold" in milestones:
        return "eat","meat_equipped"
    if action=="eat" and b["meat"]<a["meat"] and b["food"]>a["food"]:
        return "eat","meat_consumed"
    if action=="dig_down" and (milestones.intersection({"dig1","dig2","dig3"}) or
                             (a["y"]-b["y"]>=.9 and displacement(row)<1 and b["dirt"]>a["dirt"])):
        return "shelter","shaft_deepened"
    if action=="seal_above" and b["sealed"]>a["sealed"] and b["sky"]<.5:
        return "shelter","sealed_no_sky"
    if action=="sneak" and milestones.intersection({"shelter","stay"}):
        return "shelter","verified_wait"
    return None


def canceled_turns(rows):
    rejected = set()
    for i,(a,b) in enumerate(zip(rows,rows[1:])):
        if (i not in rejected and a["decision"]+1==b["decision"] and
                a["executed"].startswith("turn_") and b["executed"].startswith("turn_") and
                abs(yaw_delta(a["before"]["yaw"],b["after"]["yaw"]))<1 and
                max(displacement(a),displacement(b))<.15 and not (a["newly"] or b["newly"])):
            rejected.update((i,i+1))
    return rejected


def context(row, anchor, skill):
    a,b = row["before"],row["after"]
    action = row["executed"]
    distance = anchor["decision"]-row["decision"]
    ray = row.get("ray") or {}
    if action in MOVES and displacement(row)>=.35:
        if a["stuck"]>=2 and b["stuck"]==0:
            return "verified_local_displacement_after_stall"
        return "moving_context"
    if action.startswith("turn_") and abs(yaw_delta(a["yaw"],b["yaw"]))>=6:
        return "orientation_context"
    if action in VIEW and abs(a["pitch"]-b["pitch"])>=8:
        return "orientation_context"
    if skill=="hunt" and action=="attack" and ray.get("hit")=="entity" and ray.get("type") in ANIMALS:
        return "target_contact_before_pickup"
    if skill=="wood" and action=="chop" and distance<=2 and ray.get("type")=="log":
        return "tree_contact_before_pickup"
    if skill=="shelter" and anchor["executed"]=="sneak" and action=="sneak" and a["sky"]<.5 and a["sealed"]>=1:
        return "shelter_wait_context"
    return None


def records():
    old=json.loads((P2/"p2-dataset.json").read_text())
    included={x["path"]:x for x in old["included"]}
    old_failed={x["path"] for x in old.get("excluded", [])}
    names=[]
    for root in (P2,P21):
        names.extend((root,p) for p in sorted(root.glob("teacher-*/*/demo.npz")))
    fields=defaultdict(list)
    entries=[]
    anchors=[]
    for version,path in names:
        rel=path.relative_to(version).as_posix()
        data=load_demos([path])
        all_rows=[json.loads(line) for line in path.with_name("trace.jsonl").read_text().splitlines()]
        results=json.loads(path.with_name("result.json").read_text())
        rows=[row for row in all_rows if row["selected"]==row["executed"]]
        assert len(rows)==len(data["labels"])
        assert all(MACROS[i]==row["executed"] for row,i in zip(rows,data["labels"]))
        assert np.all(data["groups"]==results["seed"])
        assert np.all(data["mask"][np.arange(len(rows)),data["labels"]])
        entry_base=len(entries)
        rejected=canceled_turns(rows)
        marks=defaultdict(list)
        for i,row in enumerate(rows):
            skill_proof=witness(row)
            if not skill_proof:
                continue
            skill,proof=skill_proof
            anchors.append((entry_base+i,skill))
            marks[i].append(dict(anchor=row["decision"], skill=skill, reason=proof, direct=True))
            window=8 if skill=="hunt" else (4 if proof=="verified_wait" else 5)
            for j in range(i-1,max(-1,i-window-1),-1):
                prior=rows[j]
                if row["decision"]-prior["decision"]>window:
                    break
                tag=context(prior,row,skill)
                if tag is not None and j not in rejected:
                    marks[j].append(dict(anchor=row["decision"], skill=skill, reason=tag, direct=False))
        existing=included.get(rel) if version==P2 else None
        removed=set()
        span=None
        if existing:
            removed=set(existing.get("removed_blocked_attack_decisions",[])) | set(existing.get("removed_opposite_turn_decisions",[]))
            span=existing.get("witness_steps")
        for i,row in enumerate(rows):
            step=row["decision"]
            used=bool(existing and step not in removed and (not span or span[0]<=step<=span[1]))
            entries.append(dict(uid=f"{version.name}/{rel}:{step}", source=version.name, episode=f"{version.name}/{rel}",
                                task=results["task"], seed=results["seed"], action=row["executed"],
                                old_retained=used, old_whole_failed=version==P2 and rel in old_failed,
                                trajectory_goal=results["goal_met"], witnesses=marks[i], row=row))
        for key in KEYS:
            fields[key].append(data[key])
    data={k:np.concatenate(v) for k,v in fields.items()}
    assert sum(x["old_retained"] for x in entries)==783
    return data, entries, anchors


def counts(entries, indices):
    source=Counter(entries[i]["source"] for i in indices)
    tasks=Counter(entries[i]["task"] for i in indices)
    seeds=Counter(entries[i]["seed"] for i in indices)
    actions=Counter(entries[i]["action"] for i in indices)
    proofs=Counter(w["reason"] for i in indices for w in entries[i]["witnesses"])
    skills=defaultdict(Counter)
    skill_actions=defaultdict(Counter)
    for i in indices:
        for skill in {w["skill"] for w in entries[i]["witnesses"] if w["direct"]}:
            skills[skill][entries[i]["seed"]]+=1
            skill_actions[skill][entries[i]["action"]]+=1
    return dict(n=len(indices), source=source, tasks=tasks, seeds=seeds, actions=actions, proofs=proofs,
                direct_skill_seeds=skills,direct_skill_actions=skill_actions)


def ambiguity(data, entries, keep):
    exact=defaultdict(list)
    for i in range(len(entries)):
        sig=hashlib.blake2b(digest_size=16)
        for key in ("pov","vec","mask"):
            sig.update(data[key][i].tobytes())
        exact[sig.digest()].append(i)
    conflicts=[ids for ids in exact.values() if len({int(data["labels"][i]) for i in ids})>1]
    selected=set(keep)
    exact_examples=[[{k:entries[i][k] for k in ("uid","action","task","seed")} for i in clash[:5]]
                    for clash in conflicts[:12]]
    n=len(entries)
    pov=data["pov"].reshape(n,8,8,8,8,3).mean(axis=(2,4), dtype=np.float32).reshape(n,-1)/255.
    images=torch.as_tensor(pov)
    vec=torch.as_tensor(data["vec"])
    width=vec.shape[1]
    mask=data["mask"]
    keys=[(x["task"],mask[i].tobytes()) for i,x in enumerate(entries)]
    groups=defaultdict(list)
    for i,k in enumerate(keys):
        groups[k].append(i)
    seeds=data["groups"]
    pairs=[]
    for similar in groups.values():
        idx=np.array(similar)
        if len(set(seeds[idx].tolist()))<2:
            continue
        dv=torch.cdist(vec[idx],vec[idx])/math.sqrt(width)
        dp=torch.cdist(images[idx],images[idx])/math.sqrt(pov.shape[1])
        d=(dv+dp).numpy()
        d[(seeds[idx,None]==seeds[idx][None,:])|(dv.numpy()>.045)|(dp.numpy()>.06)]=np.inf
        for ii,jj in enumerate(d.argmin(axis=1)):
            if np.isfinite(d[ii,jj]):
                i,j=int(idx[ii]),int(idx[jj])
                pairs.append((i,j,float(dv[ii,jj]),float(dp[ii,jj])))
    opposite={("turn_left","turn_right"),("turn_left_big","turn_right_big"),("turn_left","turn_right_big"),
              ("turn_left_big","turn_right")}
    def evidence(x):
        i,j,dv,dp=x
        result=[]
        for k in (i,j):
            row=entries[k]["row"]
            hunt = next((event[1] for event in row["events"] if event[0]=="hunt"),None)
            result.append(dict(uid=entries[k]["uid"], action=entries[k]["action"], ray=row.get("ray"),
                               water=row.get("water_column"), hunt=hunt, teacher_state=row.get("internals")))
        return dict(vec_rms=dv,pov_rms=dp,rows=result)
    different=[x for x in pairs if entries[x[0]]["action"]!=entries[x[1]]["action"]]
    opposites=[x for x in different if tuple(sorted((entries[x[0]]["action"],entries[x[1]]["action"]))) in opposite]
    return dict(exact_duplicate_groups=sum(len(ids)>1 for ids in exact.values()),
                exact_conflicting_groups=len(conflicts), exact_conflicting_rows=sum(len(ids) for ids in conflicts),
                selected_exact_conflicts=sum(len({entries[i]["action"] for i in ids if i in selected})>1 for ids in conflicts),
                exact_examples=exact_examples, paired_cross_seed_queries=len(pairs),
                different_labels=len(different), opposite_turn_labels=len(opposites),
                selected_pair_queries=sum(i in selected and j in selected for i,j,_,_ in pairs),
                selected_pair_disagreements=sum(i in selected and j in selected for i,j,_,_ in different),
                evidence=[evidence(x) for x in sorted(opposites or different,key=lambda x:x[2]+x[3])[:12]])


def build():
    torch.set_num_threads(1)
    data,entries,anchors=records()
    ids=np.arange(len(entries))
    old=np.array([x["old_retained"] for x in entries],bool)
    local=np.array([bool(x["witnesses"]) for x in entries],bool)
    direct=np.array([any(w["direct"] for w in x["witnesses"]) for x in entries],bool)
    old_whole=np.array([x["old_whole_failed"] for x in entries],bool)
    split={
        "raw":ids, "old":ids[old], "fragments":ids[local], "direct":ids[direct],
        "removed_whole_recovered":ids[old_whole & local], "removed_whole_direct":ids[old_whole & direct],
        "new_to_selection":ids[~old & local],
    }
    report={name:counts(entries,idx.tolist()) for name,idx in split.items()}
    report["label_ambiguity"]=ambiguity(data,entries,split["fragments"].tolist())
    report["exact_eat_frames_missing"]=["P2.1 eat-1203 successful trace has no aligned BC npz"]
    (ROOT/"fragment-audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    with (ROOT/"fragment-provenance.jsonl").open("w",encoding="utf8") as handle:
        for i in split["fragments"]:
            handle.write(json.dumps({"row":int(i),**{k:v for k,v in entries[i].items() if k!="row"}},
                                    ensure_ascii=False)+"\n")
    np.savez_compressed(ROOT/"verified-fragments.npz",**{key:value[local] for key,value in data.items()})
    for name in ("raw","old","fragments","direct","removed_whole_recovered","removed_whole_direct","new_to_selection"):
        row=report[name]
        print(name,row["n"],len(row["actions"]),dict(row["seeds"]),dict(row["direct_skill_seeds"]),flush=True)
    return data,entries,split


if __name__=="__main__":
    build()

