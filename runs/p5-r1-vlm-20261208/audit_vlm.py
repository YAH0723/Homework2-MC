"""Verify the archived real rollouts and export an explicitly reviewed subset."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from mc_rl.features import INVENTORY_ITEMS, VECTOR_NAMES
from mc_rl.imitation import load_demos
from mc_rl.macros import MACROS
from survive_day.constants import EVAL_SEEDS

RUN=Path(__file__).resolve().parent
REAL={
    "AB":("wood-tools-1204-01","p2-1796552777103/teacher-train/survive_day-1204"),
    "C":("shelter-1814-01","p3-0-1796561944836/dev-a/shelter-1814"),
    "D":("water-1261-01","p2-1-1796556569404/teacher-base/shelter-1261"),
}
SPANS={
    "AB":[(2,8,"沿沙岸可见树干探索、走跳和对准"),(10,17,"首砍无收获后绕过沙坎、续砍及走进掉落处"),
          (18,24,"改换树干、重新对准并确认第三根"),(25,34,"真实物资消耗、近台放置及合成结果")],
    "C":[(1,4,"下挖三格、确认材料消耗与屋顶、开始蹲守"),(11,11,"遮蔽下安全短时停留末帧")],
    "D":[(1,3,"深水中试跳及实测上升"),(6,8,"沿沙壁中段仍持续升高"),
         (10,15,"继续上浮、空气回满后仍在水、跨沙台阶并走上岸"),
         (16,22,"干地行走且空气持续满值、转向草地恢复任务"),(24,24,"第二次挖掘进入土井并真实拾土")],
}
ENDPOINTS={"AB":{"first_log":12,"three_logs":24,"table_place":31,"sword":32,"pickaxe":34},
           "C":{"dig3":2,"tight_seal":3,"safe_wait_64":11},
           "D":{"air_full_surface":12,"verified_ground_walk":15,"dig3_after_escape":24}}

def read(path): return json.loads(path.read_text(encoding="utf8"))
def lines(path): return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s]
def save(path,doc): path.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def inventory(s):
    return {k:s.get("inventory",s).get(k,0) for k in INVENTORY_ITEMS}
def delta(a,b,k):
    return inventory(b)[k]-inventory(a)[k]
def macro(row): return row["executed"]
def angular(a,b): return abs((b-a+180)%360-180)
def tick(row): return int(row["after"].get("ticks",row.get("tick",0)))
def to_mark(row,step): return dict(step=step,ticks=tick(row),macro=macro(row))

def summarize(rows):
    repeated=0; repeat_eligible=0; waits=0; progress=0; prev=None
    effects={}
    gains=Counter()
    for i,r in enumerate(rows,1):
        m=macro(r); a,b=r["before"],r["after"]
        waits+=int(m=="sneak" and a.get("sealed",0)>0 and b.get("sky",1)==0)
        inv=inventory(a)!=inventory(b)
        travel=math.hypot(b["x"]-a["x"],b["z"]-a["z"])
        vertical=abs(b["y"]-a["y"])
        heading=angular(a["yaw"],b["yaw"])
        pitch=abs(b["pitch"]-a["pitch"])
        new=r.get("milestones",r.get("newly",[]))
        state_changed=travel>=.20 or vertical>=.25 or heading>=1 or pitch>=1 or inv or bool(new)
        progress+=state_changed
        if m==prev and m!="noop" and not (m=="sneak" and a.get("sealed",0)>0 and b.get("sky",1)==0):
            repeat_eligible+=1
            if not state_changed:
                repeated+=1
        prev=m
        for k in ("log","planks","stick","crafting_table","wooden_sword","wooden_pickaxe"):
            diff=delta(a,b,k)
            if diff>0:
                gains[k]+=int(diff)
                effects.setdefault(k,to_mark(r,i))
        if gains["log"]>=3:
            effects.setdefault("log3",to_mark(r,i))
        if m=="place_table" and delta(a,b,"crafting_table")<0 and b.get("table_near",0)>.5:
            effects.setdefault("placed",to_mark(r,i))
        if m=="seal_above" and b.get("sealed",0)>a.get("sealed",0) and b.get("sky",1)==0:
            effects.setdefault("task_sealed",to_mark(r,i))
            if delta(a,b,"dirt")<0 or delta(a,b,"cobblestone")<0:
                effects.setdefault("net_material_seal",to_mark(r,i))
        if a["air"]<299 and b["air"]>=299:
            effects.setdefault("first_air_full",to_mark(r,i))
        if "stay" in new:
            effects.setdefault("stay",to_mark(r,i))
    return dict(rows=len(rows),end_tick=tick(rows[-1]),actions=Counter(macro(r) for r in rows),
                stationary_repeat_proxy=repeated,repeat_candidates=repeat_eligible,
                state_change=progress,known_safe_waits=waits,inventory_gains=gains,first_verified=effects)

def direct_count(case, rows):
    common_crafts = {"craft_planks":"planks","craft_stick":"stick","craft_table":"crafting_table",
                     "craft_sword":"wooden_sword","craft_pickaxe":"wooden_pickaxe"}
    count=0
    for r in rows:
        a,b=r["before"],r["after"]
        m=macro(r)
        new=set(r.get("milestones",r.get("newly",[])))
        production=(delta(a,b,"log")>0 or (m in common_crafts and delta(a,b,common_crafts[m])>0)
                    or (m=="place_table" and delta(a,b,"crafting_table")<0 and b.get("table_near",0)>.5))
        shelter=((m=="dig_down" and bool(new & {"dig1","dig2","dig3"}))
                 or (m=="seal_above" and b.get("sealed",0)>a.get("sealed",0) and b.get("sky",1)==0
                     and (delta(a,b,"dirt")<0 or delta(a,b,"cobblestone")<0)))
        rise=(m in {"forward_jump","sprint_jump"} and a["air"]<299 and b["y"]-a["y"]>=.25)
        count+=int(production if case=="AB" else (shelter if case=="C" else (shelter or rise)))
    return count

def native_match(case, folder, raw, rows):
    n=len(rows)
    assert len(raw["labels"])==n
    assert raw["pov"].shape==(n,64,64,3) and raw["vec"].shape==(n,67) and raw["mask"].shape==(n,33)
    assert np.isfinite(raw["vec"]).all()
    assert raw["mask"][np.arange(n),raw["labels"]].all()
    assert [MACROS[i] for i in raw["labels"]]==[macro(r) for r in rows]
    assert all(r["action"]==i and r["source"]=="codex_vlm" and len(r["reason"].strip())>0
               for i,r in zip(raw["labels"],rows))
    assert len({r["request_id"] for r in rows})==n
    with np.load(folder/"replays/codex-vlm.npz",allow_pickle=False) as doc:
        frames=doc["frames"]
    assert frames.shape==(n+1,64,64,3)
    assert np.array_equal(frames[:-1],raw["pov"])
    for i,r in enumerate(rows):
        expected=lambda k:[k for k,_ in VECTOR_NAMES].index(k)
        a,b=r["before"],r["after"]
        assert i==r["row"] and r["seed"]==raw["groups"][i] and r["seed"] not in EVAL_SEEDS
        assert np.isclose(raw["vec"][i,expected("ticks")],a["ticks"]/24000)
        assert np.isclose(raw["vec"][i,expected("pitch")],a["pitch"]/90)
        if i:
            assert rows[i-1]["after"]==a
        png=np.asarray(Image.open(folder/r["image_before"]))
        assert np.array_equal(png[::6,::6,:],raw["pov"][i])
        assert 0<b["ticks"]-a["ticks"]<=64 and (b["ticks"]-a["ticks"])%8==0
    png_last=np.asarray(Image.open(folder/rows[-1]["image_after"]))
    assert np.array_equal(png_last[::6,::6,:],frames[-1])
    replay_text=(folder/"replays/codex-vlm.html").read_text(encoding="utf8")
    assert replay_text.count("data:image/")==n+1 and "</html>" in replay_text
    assert sha(folder/"current.json") and read(folder/"current.json")["status"]=="archived"

def main():
    report={}; selected=[]; index=[]
    output=RUN/"reviewed"
    output.mkdir(exist_ok=True)
    for case,(trial,match) in REAL.items():
        f=RUN/trial; ep=read(f/"episode.json"); rows=lines(f/"steps.jsonl"); raw=load_demos([f/"demo.npz"])
        native_match(case,f,raw,rows)
        assert ep["rows"]==len(rows) and ep["action_repeat"]==8 and ep["environment"]=="minerl"
        old=RUN.parent/match
        baseline=read(old/"result.json")
        base_rows=lines(old/"trace.jsonl")
        assert baseline["seed"]==ep["seed"] and baseline["task"]==ep["task"] and not baseline["scripted_prefix_steps"]
        assert len(base_rows)==baseline["decisions"]
        keep={}
        for first,last,reason in SPANS[case]:
            for i in range(first,last+1):
                keep[i-1]=reason
        for i,reason in sorted(keep.items()):
            row=rows[i]
            index.append(dict(episode_id=trial,task=ep["task"],seed=ep["seed"],reviewed_row=len(index),
                              raw_row=i,macro=row["executed"],reason=reason,source="codex_vlm",training_approval="pending_ta"))
        selected.append({k:val[sorted(keep)] for k,val in raw.items()})
        game=summarize(rows)
        game["comparable_direct_rows"]=direct_count(case,rows)
        game.update(endpoints={k:to_mark(rows[i-1],i) for k,i in ENDPOINTS[case].items()},
                    wall_seconds=ep["wall_seconds"],boot_seconds=round(ep["wall_seconds"]-
                        sum(r["step_seconds"]+r["idle_seconds"] for r in rows),3),
                    step_seconds=sum(r["step_seconds"] for r in rows),median_wait=median(r["idle_seconds"] for r in rows),
                    min_endpoint_air=min(r["after"]["air"] for r in rows),spawn=ep["first"],
                    last=ep["last"],review_rows=len(keep),sha256=sha(f/"demo.npz"),episode_state=ep["capture_result"])
        ref=summarize(base_rows)
        ref["comparable_direct_rows"]=direct_count(case,base_rows)
        ref["equal_prefix_direct_rows"]=direct_count(case,base_rows[:len(rows)])
        ref.update(prefix=summarize(base_rows[:len(rows)]),source=match,wall_seconds=baseline["wall_s"],
                   spawn=base_rows[0]["before"],env_milestones=baseline["milestones"])
        water_exit=next((i for i,(a,b) in enumerate(zip(base_rows,base_rows[1:]),2)
                         if (a.get("internals") or {}).get("water_escape")
                         and not (b.get("internals") or {}).get("water_escape") and b.get("water_column")
                         and 7 not in b["water_column"] and b["before"]["air"]>=299),None)
        if case=="D":
            ref["first_dry_confirmed_before_step"]=water_exit
        report[case]=dict(trial=trial,task=ep["task"],seed=ep["seed"],record=game,baseline=ref)
    data={k:np.concatenate([x[k] for x in selected]) for k in selected[0]}
    np.savez_compressed(output/"candidate-demo.npz",**data)
    assert len(load_demos([output/"candidate-demo.npz"])["labels"])==len(index)
    (output/"provenance.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in index),encoding="utf8")
    save(output/"quality.json",dict(source="codex_vlm",training_approval="pending_ta",n=len(index),
         macros=Counter(r["macro"] for r in index),trials=report,
         holdout_claim=False,qualification="Manual replay review, no generalization or student-performance claim"))
    print(json.dumps({c:dict(real=v["record"],base={k:x for k,x in v["baseline"].items() if k!="spawn"}) for c,v in report.items()},ensure_ascii=False))
if __name__=="__main__":
    main()

