"""Fixed-update offline pilot. Reuse the course BC step; never deploy these weights."""

import json
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from mc_rl.features import vector_size
from mc_rl.imitation import bc_step
from mc_rl.macros import MACROS
from mc_rl.models import ActorCritic, save_checkpoint, to_tensors
from fragment_study import records

ROOT = Path(__file__).resolve().parent
N = len(MACROS)
FOLDS = {"A":[1202,1403], "B":[1203,1204], "C":[1221,1241]}
UPDATES = 72
BATCH = 64
OBS = ("vec","pov","mask")


def score(y,pred):
    support=np.bincount(y,minlength=N)
    hits=np.bincount(y[y==pred],minlength=N)
    ratio=np.divide(hits,support,out=np.zeros(N,float),where=support>0)
    return dict(n=len(y), correct=int((y==pred).sum()),
                accuracy=float(np.mean(y==pred)) if len(y) else None,
                macro_recall=float(ratio[support>0].mean()) if len(y) else None,
                per_action={name:dict(n=int(support[i]),correct=int(hits[i]),recall=float(ratio[i]) if support[i] else None)
                            for i,name in enumerate(MACROS)})


@torch.no_grad()
def evaluate(model,data,entries,validation,direct):
    outputs=[]
    model.eval()
    for start in range(0,len(validation),128):
        batch=validation[start:start+128]
        logits,_=model(to_tensors({k:data[k][batch] for k in OBS},"cpu"))
        outputs.extend(logits.argmax(1).cpu().tolist())
    y=data["labels"][validation]
    pred=np.array(outputs)
    stats=score(y,pred)
    group=data["groups"][validation]
    per_seed={int(seed):score(y[group==seed],pred[group==seed])["macro_recall"] for seed in sorted(set(group))}
    by_direct={}
    for skill in ("wood","craft","tools","hunt","eat","shelter"):
        reached=np.array([any(w["direct"] and w["skill"]==skill for w in entries[i]["witnesses"]) for i in validation])
        by_direct[skill]=score(y[reached],pred[reached])
    stats.update(seed_balanced_macro_recall=float(np.mean(list(per_seed.values()))),
                 per_seed_macro_recall=per_seed, direct=score(y[direct],pred[direct]),
                 per_skill_direct=by_direct, predicted=Counter(MACROS[i] for i in outputs))
    return stats


def fit(data, entries, train, variant):
    rng=np.random.default_rng(23)
    torch.manual_seed(23)
    model=ActorCritic(vector_size(),N,arch="cnn",pov_size=64)
    optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
    y=data["labels"]
    class_count=np.bincount(y[train],minlength=N)
    observed=class_count>0
    weights=np.zeros(N,np.float32)
    weights[observed]=(class_count[observed]/len(train))**(-.5)
    weights/=(weights*class_count).sum()/len(train)
    probs=None
    if variant=="tempered":
        clusters=Counter((entries[i]["task"],entries[i]["seed"]) for i in train)
        probs=np.array([1./np.sqrt(class_count[y[i]] * clusters[entries[i]["task"],entries[i]["seed"]])
                        for i in train])
        probs=np.minimum(probs,8*probs.min())
        probs/=probs.sum()
        weights=observed.astype(np.float32)
    weight=torch.from_numpy(weights)
    losses=[]
    exposures=Counter()
    for _ in range(UPDATES):
        idx=rng.choice(train,size=BATCH,p=probs)
        exposures.update(MACROS[i] for i in y[idx])
        loss=bc_step(model,optimizer,to_tensors({key:data[key][idx] for key in OBS},"cpu"),
                     torch.from_numpy(y[idx]),weight)
        if not np.isfinite(loss):
            raise FloatingPointError("Non-finite BC loss")
        losses.append(loss)
    return model,dict(train_n=len(train), loss_first=losses[0],loss_last=losses[-1],
                      train_support={MACROS[i]:int(n) for i,n in enumerate(class_count)},
                      optimizer_exposure=exposures)


def alignment(entries):
    counts=Counter()
    for e in entries:
        for ev in e["row"]["events"]:
            if ev[0]=="align" and len(ev)>=4 and ev[3]==e["action"] and abs(ev[2])>=100:
                counts["raw"]+=1
                counts["with_fragment"]+=bool(e["witnesses"])
                counts[f"task:{e['task']}"]+=1
                if not any(k.startswith("example") for k in counts):
                    example={"uid":e["uid"],"chosen":e["action"],"relative_yaw":ev[2],
                             "ray":e["row"]["ray"],"internal_target":e["row"]["internals"].get("target")}
                    counts["example_recorded"]=1
                break
    return {"counts":counts,"example":example if counts else None}


def main():
    torch.set_num_threads(1)
    started=monotonic()
    data,entries,_=records()
    p2=np.array([e["source"].startswith("p2-179") for e in entries])
    local=np.array([bool(e["witnesses"]) for e in entries])
    direct=np.array([any(w["direct"] for w in e["witnesses"]) for e in entries])
    old=np.array([e["old_retained"] for e in entries])
    evidence={"selection":"fixed endpoint, no release selected","settings":dict(updates=UPDATES,batch=BATCH,seed=23,
              arch="cnn",resolution=64,device="cpu",learning_rate=.0003),
              "folds":{},"offscreen_alignment":alignment(entries)}
    for name,seeds in FOLDS.items():
        held=np.isin(data["groups"],seeds)
        val=np.flatnonzero(held&local)
        holdout_direct=direct[val]
        majority=Counter(data["labels"][val].tolist()).most_common(1)[0]
        group=evidence["folds"][name]={"held_seeds":seeds,"n":int(len(val)),"direct_n":int(holdout_direct.sum()),
                                     "runs":{},"optimistic_majority":dict(action=MACROS[majority[0]],correct=majority[1])}
        for sampler in ("ordinary","tempered"):
            for selection,sel in (("whole",old),("fragments",local)):
                label=f"{selection}-{sampler}"
                idx=np.flatnonzero(~held&p2&sel)
                assert not set(data["groups"][idx]).intersection(seeds)
                model,train_report=fit(data,entries,idx,sampler)
                val_report=evaluate(model,data,entries,val,holdout_direct)
                group["runs"][label]={"train":train_report,"val":val_report}
                save_checkpoint(ROOT/f"pilot-{name}-{label}.pt",model,
                                {"purpose":"offline development only","held_seeds":seeds,"updates":UPDATES})
                print(name,label,len(idx),len(val),val_report["accuracy"],
                      val_report["macro_recall"],val_report["seed_balanced_macro_recall"],
                      val_report["direct"]["macro_recall"],max(val_report["predicted"].values())/len(val),flush=True)
    evidence["runtime_s"]=round(monotonic()-started,2)
    (ROOT/"offline-pilot.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+"\n")
    print("CPU_SECONDS",evidence["runtime_s"],flush=True)


if __name__=="__main__":
    main()

