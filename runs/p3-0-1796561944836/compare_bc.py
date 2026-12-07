import argparse
from collections import Counter, defaultdict
import json
from math import hypot
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F
from mc_rl.features import vector_size
from mc_rl.imitation import bc_step, load_demos
from mc_rl.macros import MACROS, NUM_MACROS
from mc_rl.models import ActorCritic, save_checkpoint, to_tensors
from survive_day.constants import EVAL_SEEDS

ROOT=Path(__file__).resolve().parent
P22=ROOT.parent/"p2-2-1796560584445"
sys.path.insert(0,str(P22))
from fragment_study import KEYS, MOVES, canceled_turns, context, records, witness

OBS=("vec","pov","mask")
GROUPS=("wood","craft","tools","hunt","eat","shelter","water_escape","table_recovery")
STAGES=(40,80,120)
BENCH_RESERVE={1241,1403}


def load_attempt(path, role):
    data=load_demos([path])
    path_trace=path.with_name("trace.jsonl")
    meta=json.loads(path.with_name("result.json").read_text())
    all_rows=[json.loads(line) for line in path_trace.read_text().splitlines()]
    rows=[row for row in all_rows if row["label_row"] is not None]
    seed=meta["seed"]
    assert seed not in EVAL_SEEDS
    assert len(rows)==len(data["labels"])==meta["saved_teacher_labels"]
    assert np.all(data["groups"]==seed)
    assert np.all(data["mask"][np.arange(len(rows)),data["labels"]])
    assert all(row["label_row"]==i and row["source"]=="rule_teacher" and row["selected"]==row["executed"]==
               MACROS[data["labels"][i]] for i,row in enumerate(rows))
    indices={r["decision"]:i for i,r in enumerate(rows)}
    bad=canceled_turns(rows)
    marks=defaultdict(list)
    def mark(i,skill,proof,direct,anchor):
        marks[i].append(dict(skill=skill,reason=proof,direct=direct,anchor=anchor))
    for i,row in enumerate(rows):
        observed=witness(row)
        if observed:
            skill,reason=observed
            mark(i,skill,reason,True,row["decision"])
            window=8 if skill in ("wood","hunt") else 5
            for j in range(i-1,-1,-1):
                age=row["decision"]-rows[j]["decision"]
                if age>window:
                    break
                note=context(rows[j],row,skill)
                if j not in bad and note:
                    mark(j,skill,note,False,row["decision"])
        if row["executed"]!="place_table" or not observed:
            continue
        before=[a for a in all_rows if 0<row["decision"]-a["decision"]<=16 and
                a["selected"]!="craft_table" and a["after"]["crafting_table"]>a["before"]["crafting_table"]]
        after=[a for a in rows[i+1:i+8] if a["decision"]-row["decision"]<=9 and
               a["executed"] in ("craft_pickaxe","craft_sword") and witness(a)]
        if before and after:
            mark(i,"table_recovery","table_repicked_then_replaced_and_tool_crafted",True,row["decision"])
            for a in after:
                mark(indices[a["decision"]],"table_recovery","tool_after_replacement",True,row["decision"])
    for i in range(1,len(all_rows)):
        prev,now=all_rows[i-1:i+1]
        if not prev["internals"].get("water_escape") or now["internals"].get("water_escape"):
            continue
        if not now["water_column"] or 7 in now["water_column"] or now["before"]["air"]<299:
            continue
        window=all_rows[max(0,i-13):i]
        movement=[]
        for a in window:
            j=indices.get(a["decision"])
            if j is None or j in bad or not a["internals"].get("water_escape"):
                continue
            d=hypot(a["after"]["x"]-a["before"]["x"],a["after"]["z"]-a["before"]["z"])
            if a["executed"] in MOVES and d>=.18:
                movement.append(j)
                mark(j,"water_escape","movement_before_confirmed_dry_transition",False,now["decision"])
            if a["executed"].startswith("turn_") and context(a,now,"water_escape"):
                mark(j,"water_escape","alignment_before_confirmed_dry_transition",False,now["decision"])
        if movement:
            mark(movement[-1],"water_escape","confirmed_exit",True,now["decision"])
    metadata=[dict(uid=f"{path.parent.relative_to(ROOT).as_posix()}:{row['decision']}", source=role,
                   task=meta["task"], seed=seed, action=row["executed"], witnesses=marks[i],
                   episode=path.parent.relative_to(ROOT).as_posix(), old_retained=False)
              for i,row in enumerate(rows)]
    return data,metadata


def save_demo(out,data,idx):
    idx=np.asarray(idx,dtype=int)
    np.savez_compressed(out,**{key:values[idx] for key,values in data.items()})


def describe(entries,idx):
    skills=defaultdict(Counter)
    for i in idx:
        for w in {w["skill"] for w in entries[i]["witnesses"] if w["direct"]}:
            skills[w][entries[i]["seed"]]+=1
    return dict(rows=len(idx), tasks=Counter(entries[i]["task"] for i in idx),
                worlds=Counter(entries[i]["seed"] for i in idx), actions=Counter(entries[i]["action"] for i in idx),
                reasons=Counter(w["reason"] for i in idx for w in entries[i]["witnesses"]),
                sources=Counter(entries[i]["source"] for i in idx), direct_skill_worlds=skills)


def load_corpus():
    hist,hist_rows,_=records()
    parts=[hist]
    entries=[{k:v for k,v in row.items() if k!="row"} for row in hist_rows]
    for part in ("train-a","train-extra","dev-a","dev-extra"):
        for path in sorted((ROOT/part).glob("*/demo.npz")):
            data,rows=load_attempt(path,part)
            parts.append(data)
            entries.extend(rows)
    data={key:np.concatenate([d[key] for d in parts]) for key in KEYS}
    assert not set(data["groups"]).intersection(EVAL_SEEDS)
    old,fragment,new,dev,newraw,devraw=([] for _ in range(6))
    for i,row in enumerate(entries):
        source=row["source"]
        witnessed=bool(row["witnesses"])
        if source.startswith("train-"):
            newraw.append(i)
            if witnessed:
                new.append(i)
        elif source.startswith("dev-"):
            devraw.append(i)
            if witnessed:
                dev.append(i)
        elif row["seed"] in BENCH_RESERVE:
            if witnessed:
                dev.append(i)
        else:
            if row["old_retained"]:
                old.append(i)
            if witnessed:
                fragment.append(i)
    assert not (set(data["groups"][old+fragment+new]) & set(data["groups"][dev]))
    assert not (set(data["groups"][old+fragment+new+dev]) & set(range(1821,1837)))
    audit={key:describe(entries,idx) for key,idx in
           (("historical_whole",old),("historical_fragments",fragment),("targeted_fragments",new),
            ("validation",dev),("raw_train_new",newraw),("raw_dev_new",devraw))}
    (ROOT/"data-audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2)+"\n")
    with (ROOT/"samples.jsonl").open("w",encoding="utf8") as f:
        for role,inds in (("old",old),("fragment",fragment),("new",new),("validation",dev)):
            for i in inds:
                f.write(json.dumps(dict(row=i,role=role,**entries[i]),ensure_ascii=False)+"\n")
    return data,entries,old,fragment,new,dev,audit


def coverage_subset(indices,n,entries,rng):
    if n>=len(indices):
        return sorted(indices)
    by_action=defaultdict(list)
    for i in indices:
        by_action[entries[i]["action"]].append(i)
    keep=[]
    for label in sorted(by_action,key=lambda key:len(by_action[key])):
        if len(keep)>=n:
            break
        choices=by_action[label]
        direct=[i for i in choices if any(w["direct"] for w in entries[i]["witnesses"])]
        keep.append(int(rng.choice(direct or choices)))
    rest=sorted(set(indices)-set(keep))
    keep.extend(int(i) for i in rng.choice(rest,n-len(keep),replace=False))
    return sorted(keep)


def balanced_target(idx,n,entries,rng):
    chain=("eat","hunt","table_recovery","water_escape","wood","craft","tools","shelter")
    pools=defaultdict(lambda:defaultdict(list))
    for i in idx:
        skills={w["skill"] for w in entries[i]["witnesses"]}
        priority=next((k for k in chain if k in skills),entries[i]["task"])
        pools[priority][entries[i]["seed"]].append(i)
    for world_map in pools.values():
        for rows in world_map.values():
            rng.shuffle(rows)
            rows.sort(key=lambda i:not any(w["direct"] for w in entries[i]["witnesses"]),reverse=True)
    chosen=[]
    while len(chosen)<n and any(pools.values()):
        for skill in chain:
            world_map=pools[skill]
            if not world_map:
                continue
            seed=min(world_map,key=lambda g:sum(entries[i]["seed"]==g for i in chosen))
            chosen.append(world_map[seed].pop())
            if not world_map[seed]:
                del world_map[seed]
            if len(chosen)==n:
                break
    return sorted(chosen)


def score(y,pred):
    support=np.bincount(y,minlength=NUM_MACROS)
    hits=np.bincount(y[y==pred],minlength=NUM_MACROS)
    use=support>0
    recall=np.divide(hits,support,out=np.zeros(NUM_MACROS,float),where=use)
    return dict(n=int(len(y)), correct=int(hits.sum()), accuracy=float(np.mean(y==pred)) if len(y) else None,
                mean_recall=float(recall[use].mean()) if use.any() else None,
                classes={name:dict(n=int(support[j]),hits=int(hits[j]),recall=float(recall[j]) if use[j] else None)
                         for j,name in enumerate(MACROS)})


@torch.no_grad()
def validation(model,data,entries,idx):
    model.eval()
    outputs=[]
    losses=[]
    for start in range(0,len(idx),128):
        batch=idx[start:start+128]
        logits,_=model(to_tensors({key:data[key][batch] for key in OBS},"cpu"))
        outputs.extend(logits.argmax(1).tolist())
        losses.extend(F.cross_entropy(logits,torch.from_numpy(data["labels"][batch]),reduction="none").tolist())
    y=data["labels"][idx]
    pred=np.asarray(outputs,dtype=int)
    worlds=data["groups"][idx]
    skills={name:np.array([any(w["skill"]==name for w in entries[i]["witnesses"]) for i in idx]) for name in GROUPS}
    per_skill={}
    macro_by_skill=[]
    for skill,mask in skills.items():
        span=score(y[mask],pred[mask])
        direct=np.array([any(w["skill"]==skill and w["direct"] for w in entries[i]["witnesses"]) for i in idx])
        span["direct"]=score(y[direct],pred[direct])
        span["worlds"]={}
        for world in np.unique(worlds[mask]):
            z=mask&(worlds==world)
            cell=score(y[z],pred[z])
            span["worlds"][int(world)]=dict(n=int(z.sum()),mean_recall=cell["mean_recall"])
        if span["worlds"]:
            macro_by_skill.append(float(np.mean([x["mean_recall"] for x in span["worlds"].values()])))
        per_skill[skill]=span
    total=score(y,pred)
    total.update(loss=float(np.mean(losses)), selection_score=float(np.mean(macro_by_skill)),
                 by_skill=per_skill, predicted=Counter(MACROS[i] for i in pred), worlds=Counter(worlds.tolist()))
    return total


def train_variant(name,data,entries,idx,val):
    torch.manual_seed(23)
    rng=np.random.default_rng(23)
    model=ActorCritic(vector_size(),NUM_MACROS,arch="cnn",pov_size=64)
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    classes=np.bincount(data["labels"][idx],minlength=NUM_MACROS)
    freq=classes/len(idx)
    weights=np.where(classes>0,1./np.sqrt(np.maximum(freq,1e-7)),0.)
    weights/=(weights*freq).sum()
    weights=torch.as_tensor(weights,dtype=torch.float32)
    best=None
    histories=[]
    losses=[]
    for step in range(1,max(STAGES)+1):
        model.train()
        sample=rng.choice(idx,64,replace=len(idx)<64)
        loss=bc_step(model,optimizer,to_tensors({k:data[k][sample] for k in OBS},"cpu"),
                     torch.from_numpy(data["labels"][sample]),weights)
        if not np.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        losses.append(loss)
        if step not in STAGES:
            continue
        result=validation(model,data,entries,val)
        info=dict(update=step,mean_train_loss_last_40=float(np.mean(losses[-40:])),validation=result)
        histories.append(info)
        if best is None or (result["selection_score"],-result["loss"])>(
                best["validation"]["selection_score"],-best["validation"]["loss"]):
            best=info
            save_checkpoint(ROOT/f"bc-{name}.pt",model,dict(stage="p3_bc",variant=name,updates=step,task_groups=list(GROUPS)))
    print("VARIANT",name,len(idx),"best",best["update"],best["mean_train_loss_last_40"],
          best["validation"]["selection_score"],best["validation"]["mean_recall"],
          dict(best["validation"]["predicted"]),flush=True)
    return dict(unique_n=len(idx),train=describe(entries,idx),best=best,snapshots=histories)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit-only",action="store_true")
    args=parser.parse_args()
    started=monotonic()
    torch.set_num_threads(1)
    data,entries,old,fragment,new,dev,audit=load_corpus()
    for name,row in audit.items():
        print("DATA",name,row["rows"],dict(row["worlds"]),dict(row["direct_skill_worlds"]),flush=True)
    if args.audit_only:
        return
    assert min(len(old),len(fragment))>=60 and len(dev)>=30 and len(set(data["groups"][dev]))>=3
    assert len(new)>=25, "Insufficient supplemental fragments"
    rng=np.random.default_rng(23)
    fixed=min(len(old),len(fragment))
    target=balanced_target(new,min(len(new),round(fixed*.55)),entries,rng)
    variants={"whole":coverage_subset(old,fixed,entries,rng),
              "fragments":coverage_subset(fragment,fixed,entries,rng),
              "targeted-matched":coverage_subset(fragment,fixed-len(target),entries,rng)+target,
              "targeted-full":sorted(fragment+new)}
    evidence=dict(settings=dict(arch="cnn",lr=.0003,batch=64,updates=STAGES,
                                sampling="per-batch uniform rows; inverse-sqrt training-label loss weight",
                                sampler_seed=23,selection="equal skill mean of equally weighted world macro recalls"),
                  validation=audit["validation"],results={})
    for name,idx in variants.items():
        assert not set(data["groups"][idx])&set(data["groups"][dev])
        save_demo(ROOT/f"data-{name}.npz",data,idx)
        evidence["results"][name]=train_variant(name,data,entries,idx,np.asarray(dev,dtype=int))
    winner=max(variants,key=lambda k:(evidence["results"][k]["best"]["validation"]["selection_score"],
                                      -evidence["results"][k]["best"]["validation"]["loss"]))
    comparator="whole" if winner!="whole" else "targeted-matched"
    evidence.update(best_variant=winner, comparator=comparator,offline_wall_s=round(monotonic()-started,2))
    (ROOT/"bc-comparison.json").write_text(json.dumps(evidence,indent=2,ensure_ascii=False)+"\n")
    (ROOT/"locked-weights.json").write_text(json.dumps(dict(selected_variant=winner,
         locked_weights={"selected":str(ROOT/f"bc-{winner}.pt"),"comparison":str(ROOT/f"bc-{comparator}.pt")}),indent=2)+"\n")


if __name__=="__main__":
    main()

