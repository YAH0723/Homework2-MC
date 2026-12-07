from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import csv
import importlib.util
import json

import numpy as np
import torch
import torch.nn.functional as F

from mc_rl.agents import PolicyAgent
from mc_rl.features import task_of_vectors, vector_size
from mc_rl.imitation import bc_step, load_demos
from mc_rl.macros import MACROS, MACRO_INDEX, NUM_MACROS
from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint, to_tensors
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.tasks import TASKS

ROOT = Path(__file__).resolve().parent
P2 = Path("runs/p2-1796552777103")
P1 = Path("runs/stage2-route3-reviewed-1796551697216/minerl")
CSV = ROOT / "confusion"
CSV.mkdir(exist_ok=True)
FORWARD = MACRO_INDEX["forward"]
OBS = ("vec", "pov", "mask")
torch.set_num_threads(1)


def save(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def counts(labels):
    return np.bincount(labels, minlength=NUM_MACROS)


def distribution(data):
    labels = data["labels"]
    n = len(labels)
    tasks = task_of_vectors(data["vec"])
    return {"n": n, "tasks": {TASKS[i].name: t for i, t in Counter(tasks.tolist()).items()},
            "seeds": dict(Counter(data["groups"].tolist())),
            "actions": {name: {"n": int(v), "percent": round(100 * int(v) / max(1, n), 4)}
                        for name, v in zip(MACROS, counts(labels))}}


def subset(data, idx):
    return {name: value[idx] for name, value in data.items()}


def combine(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def weights(labels, balance):
    n = counts(labels)
    freq = n / n.sum()
    w = np.where(n > 0, (1.0 / np.maximum(freq, 1e-6)) ** balance, 0.0)
    return torch.as_tensor(w / (w * freq).sum(), dtype=torch.float32)


def new_model(seed=23):
    torch.manual_seed(seed)
    return ActorCritic(vector_size(), NUM_MACROS, arch="cnn", pov_size=64)


@torch.no_grad()
def logits_for(model, data):
    model.eval()
    buffer = []
    for i in range(0, len(data["labels"]), 128):
        logits, _ = model(to_tensors({k: data[k][i:i+128] for k in OBS}, "cpu"))
        buffer.append(logits.numpy())
    return np.concatenate(buffer)


def score(model, data, name=None):
    logits = logits_for(model, data)
    probs = torch.from_numpy(logits).softmax(-1).numpy()
    pred = logits.argmax(-1)
    y = data["labels"]
    matrix = np.zeros((NUM_MACROS, NUM_MACROS), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    support = matrix.sum(-1)
    if name is not None:
        with (CSV / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            out=csv.writer(handle)
            out.writerow(["actual/predicted", *MACROS])
            out.writerows((label, *row) for label, row in zip(MACROS, matrix))
    rows = np.arange(len(y))
    best_two = np.partition(logits, -2, axis=-1)[:, -2:]
    return {"n": len(y), "acc": float(np.mean(pred == y)), "correct": int(np.count_nonzero(pred == y)),
            "class_mean_recall": float(np.mean(matrix.diagonal()[support > 0] / support[support > 0])),
            "predicted": {MACROS[i]: n for i,n in Counter(pred.tolist()).items()},
            "actual_forward": int(np.count_nonzero(y == FORWARD)),
            "forward_valid": int(np.count_nonzero(data["mask"][:,FORWARD])),
            "forward_prob": [round(float(x), 5) for x in np.quantile(probs[:,FORWARD],[0,.5,1])],
            "median_max_prob": round(float(np.median(probs.max(-1))),5),
            "median_legal_actions": float(np.median(data["mask"].sum(-1))),
            "mean_alt_sample_prob": float(np.mean(1-probs[:,FORWARD])),
            "median_entropy": float(np.median(-(probs*np.log(np.maximum(probs,1e-30))).sum(-1))),
            "median_margin": float(np.median(best_two[:,1]-best_two[:,0])),
            "masked_probability_max": float(probs[~data["mask"]].max(initial=0)),
            "invalid_prediction": int(np.count_nonzero(~data["mask"][rows,pred])),
            "nonfinite_legal_logits": int(np.count_nonzero(~np.isfinite(logits[data["mask"]]))),
            "observed_classes": {name: {"support": int(n), "correct": int(matrix[i,i])}
                                 for i,(name,n) in enumerate(zip(MACROS,support)) if n}}


def audit_data():
    manifest=json.loads((P2/"p2-dataset.json").read_text())
    paths=sorted(P2.glob("teacher-*/*/demo.npz"))
    all_raw={p.relative_to(P2).as_posix():load_demos([p]) for p in paths}
    old_spec=importlib.util.spec_from_file_location("p2_original_assembly", P2/"p2_bc.py")
    old=importlib.util.module_from_spec(old_spec)
    old_spec.loader.exec_module(old)
    raw=combine(list(all_raw.values()))
    slices=[]
    removal={}
    chosen={}
    for item in manifest["included"]:
        filename=item["path"]
        p=P2/filename
        original=all_raw[filename]
        trace=[json.loads(line) for line in p.with_name("trace.jsonl").read_text().splitlines()]
        accepted=[r for r in trace if r["selected"]==r["executed"]]
        assert len(accepted)==len(original["labels"])
        index={r["decision"]:i for i,r in enumerate(accepted)}
        drop_by_reason={}
        for k in ("removed_opposite_turn_decisions", "removed_blocked_attack_decisions"):
            drop_by_reason[k]=[index[i] for i in item[k]]
        span=item.get("witness_steps")
        if span:
            drop_by_reason["outside_verified_window"]=[i for i,r in enumerate(accepted)
                                                       if not span[0]<=r["decision"]<=span[1]]
        keep=np.ones(len(original["labels"]),bool)
        for reason, idx in drop_by_reason.items():
            novel=[i for i in idx if keep[i]]
            if novel:
                removal.setdefault(reason,[]).append(subset(original, novel))
                keep[novel]=False
        data, _=old.filter_oscillating_pairs(p,span)
        assert np.array_equal(data["labels"],original["labels"][keep])
        assert all(np.array_equal(data[k],original[k][keep]) for k in OBS)
        chosen[filename]=data
        slices.append(data)
    not_selected=sorted(set(all_raw)-set(chosen))
    removal["whole_trajectory_unreached_goal"]=[all_raw[x] for x in not_selected]
    used=combine(slices)
    train=subset(used,used["groups"]%20!=1)
    val=subset(used,used["groups"]%20==1)
    raw_train=subset(raw,raw["groups"]%20!=1)
    raw_val=subset(raw,raw["groups"]%20==1)
    removed={reason: distribution(combine(parts)) for reason,parts in removal.items()}
    assert len(raw["labels"])==2643 and len(used["labels"])==783
    assert sum(v["n"] for v in removed.values())==1860
    w=weights(train["labels"],.5)
    save("data-funnel.json",{"raw":distribution(raw),"used":distribution(used),"train":distribution(train),
            "val":distribution(val),"raw_train_role":distribution(raw_train),"raw_val_role":distribution(raw_val),
            "removed":removed,"not_selected":not_selected,
            "train_weight":{n:float(z) for n,z in zip(MACROS,w)},
            "illegal_raw_labels":int(np.count_nonzero(~raw["mask"][np.arange(len(raw["labels"])),raw["labels"]]))})
    return {"raw":raw,"used":used,"train":train,"val":val,"raw_train_role":raw_train,"raw_val_role":raw_val}


def audit_models(data):
    paths={"v0_bc":P1/"bc/bc.pt","v1_bc":P2/"bc/bc.pt"}
    major=counts(data["train"]["labels"]).argmax()
    out={"majority":MACROS[major],"baseline":{}, "models":{}}
    for name,rows in data.items():
        out["baseline"][name]=float(np.mean(rows["labels"]==major))
    for name,p in paths.items():
        model,extra=load_checkpoint(p)
        out["models"][name]={"sha256":sha256(p.read_bytes()).hexdigest(),"checkpoint":str(p),
                             "config":model.config(),"extra":extra,
                             "subsets":{key:score(model,d,f"{name}-{key}") for key,d in data.items()}}
    record={}
    for folder in sorted((P2/"bc-real-eval").glob("v1-*")):
        rows=[json.loads(line) for line in (folder/"trace.jsonl").read_text().splitlines()]
        record[folder.name]={"chosen":dict(Counter(r["selected"] for r in rows)),
                             "executed":dict(Counter(r["executed"] for r in rows)),
                             "selected_to_executed_mismatches":sum(r["selected"]!=r["executed"] for r in rows),
                             "forward_primitive_calls":sum(c["keys"].get("forward",0)==1
                                                           for r in rows for c in r["emitted"]),
                             "primitive_calls":sum(len(r["emitted"]) for r in rows)}
    out["historic_real_execution"]=record

    # Identical raw state, two independent entry paths, same task and checkpoint.
    model=load_checkpoint(paths["v1_bc"])[0]
    matches=0
    class Capture(PolicyAgent):
        def choose(self, raw, state):
            self.decision_state=state.copy()
            self.chosen=super().choose(raw,state)
            return self.chosen
    for task in ("wood","craft","shelter","survive_day"):
        for repeat in (1,8):
            env=TaskEnv(make_base_factory("mock",privileged=False,action_repeat=repeat),action_repeat=repeat)
            env.reset(task,1402)
            raw=env.base._obs()
            reference=env.observation(raw)
            a=Capture(model,task=task,deterministic=True,pov_size=model.pov_size)
            bottom=a(raw,env.base)
            obs=to_tensors({k:reference[k][None] for k in OBS},"cpu")
            with torch.no_grad():
                idx=int(model.act(obs,deterministic=True)[0][0])
            assert a.chosen==MACROS[idx]
            # Explicit comparison to rule out a coincidental matching argmax.
            from mc_rl.features import vectorize, snapshot, pov_array
            from mc_rl.macros import action_mask
            snap=a.decision_state
            assert np.array_equal(reference["vec"], vectorize(snap,a.task_index,len(TASKS)))
            assert np.array_equal(reference["pov"], pov_array(raw,a.pov_size))
            assert np.array_equal(reference["mask"], action_mask(snap))
            if a.chosen=="forward":
                assert bottom["forward"]==1
            matches+=1
            env.close()
    out["fresh_mock_feature_and_action_parity"]=matches
    save("model-audit.json",out)
    return out


def epoch_replay(data):
    used=data["used"]
    train_idx=np.flatnonzero(used["groups"]%20!=1)
    rng=np.random.default_rng(23)
    model=new_model()
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    w=weights(used["labels"][train_idx], .5)
    shipped=load_checkpoint(P2/"bc/bc.pt")[0]
    stages=[]
    for epoch in range(1,7):
        model.train()
        rng.shuffle(train_idx)
        losses=[]
        for start in range(0,len(train_idx),64):
            i=train_idx[start:start+64]
            obs=to_tensors({k:used[k][i] for k in OBS},"cpu")
            losses.append(bc_step(model,optimizer,obs,torch.from_numpy(used["labels"][i]),w))
        row={"epoch":epoch,"loss":float(np.mean(losses)),
             "matches_shipped":all(torch.equal(x,shipped.state_dict()[k]) for k,x in model.state_dict().items()),
             "train":score(model,data["train"]),"val":score(model,data["val"])}
        stages.append(row)
    assert stages[0]["matches_shipped"]
    save("epoch-replay.json",stages)


def tiny_fits(data):
    data=data["train"]
    rng=np.random.default_rng(81)
    names=("forward","chop","craft_planks","craft_stick","craft_table","place_table",
           "craft_sword","equip_sword","dig_down","seal_above")
    chosen=[]
    selection={}
    for name in names:
        pool=np.flatnonzero(data["labels"]==MACRO_INDEX[name]).copy()
        rng.shuffle(pool)
        unique={}
        for i in pool:
            key=sha256(b"".join(data[k][i].tobytes() for k in OBS)).hexdigest()
            unique.setdefault(key,int(i))
        limit=20 if name=="forward" else 3
        sample=list(unique.values())[:limit]
        if sample:
            chosen.extend(sample)
        selection[name]={"available_unique":len(unique),"used":len(sample)}
    mini=subset(data,np.array(chosen))
    obs=to_tensors({k:mini[k] for k in OBS},"cpu")
    y=torch.from_numpy(mini["labels"])
    out={"selection":selection,"n":len(y),"purpose":"same-sample fit only", "runs":{}}
    for name,balance in (("uniform",0.0),("inverse_sqrt",.5)):
        t=perf_counter()
        model=new_model(67)
        opt=torch.optim.Adam(model.parameters(),lr=1e-3)
        w=weights(mini["labels"],balance)
        orig=model.pi.weight.detach().clone()
        log=[]
        for step in range(1,121):
            model.train()
            loss=bc_step(model,opt,obs,y,w)
            if step in (1,5,15,30,60,120):
                m=score(model,mini)
                log.append({"steps":step,"loss":loss,"acc":m["acc"],
                            "class_mean_recall":m["class_mean_recall"],"predicted":m["predicted"]})
        grad=model.pi.weight.grad
        assert grad is not None and torch.isfinite(grad).all()
        torch.manual_seed(20)
        model.eval()
        with torch.no_grad():
            logits,_=model(obs)
            deterministic = model.act(obs,deterministic=True)[0].numpy()
            sampler = torch.distributions.Categorical(logits=logits)
            sampled = sampler.sample((128,)).numpy()
        out["runs"][name]={"seconds":round(perf_counter()-t,3),"steps":log,"class_weights":w.tolist(),
                            "actor_delta":float(torch.linalg.vector_norm(model.pi.weight.detach()-orig)),
                            "actor_grad_norm":float(torch.linalg.vector_norm(grad)),
                            "sampled_acc":float(np.mean(sampled==y.numpy()[None,:])),
                            "sampled_diff_from_argmax":float(np.mean(sampled!=deterministic[None,:])),
                            "argmax_acc":float(np.mean(deterministic==y.numpy()))}
        save_checkpoint(ROOT/f"tiny_{name}.pt",model,{"purpose":"offline memorization check only"})
    save("tiny-fits.json",out)
    return out


if __name__=="__main__":
    dataset=audit_data()
    audited=audit_models(dataset)
    print("BASELINE",audited["majority"],audited["baseline"],flush=True)
    for name,data in audited["models"].items():
        print("MODEL",name,{k:{x:y for x,y in v.items() if x in ("n","acc","class_mean_recall","predicted","forward_prob","median_margin","median_entropy")} for k,v in data["subsets"].items()},flush=True)
    epoch_replay(dataset)
    result=tiny_fits(dataset)
    print("TINY", {k:{"n":result["n"],"early":v["steps"][2],"end":v["steps"][-1],"argmax_acc":v["argmax_acc"],"sampled_acc":v["sampled_acc"]} for k,v in result["runs"].items()},flush=True)

