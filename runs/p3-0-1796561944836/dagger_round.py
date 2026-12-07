"""Single documented DAgger round, retaining the same validation set as BC."""
from collections import Counter
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from mc_rl.imitation import collect, bc_step, load_demos
from mc_rl.models import load_checkpoint, save_checkpoint, to_tensors
from mc_rl.macros import MACROS, NUM_MACROS
from mc_rl.vec_env import SubprocVecEnv
from mc_rl.render import render_all_replays
from compare_bc import OBS, KEYS, load_corpus, validation

ROOT=Path(__file__).resolve().parent


def main():
    variant=sys.argv[1]
    cap=int(sys.argv[2])
    assert 2<=cap<=512
    torch.set_num_threads(1)
    torch.manual_seed(23)
    rng=np.random.default_rng(23)
    out=ROOT/"dagger"
    out.mkdir()
    model,_=load_checkpoint(ROOT/f"bc-{variant}.pt","cpu")
    original=load_demos([ROOT/f"data-{variant}.npz"])
    held,entries,_,_,_,dev,_=load_corpus()
    baseline=validation(model,held,entries,np.array(dev))
    gate=json.loads((ROOT/"locked-gate.json").read_text())
    assert gate["open_mixed"]
    tasks=(gate["repeated_skills"][0], "craft" if gate["repeated_skills"][0]!="craft" else "shelter")
    arrays=[original]
    summaries=[]
    started=monotonic()
    v=SubprocVecEnv(1,dict(kind="minerl", privileged=True, expert=True, action_repeat=8,
                           pov_size=64, env_vars={"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}))
    try:
        step_one=v.step_one
        issued=[]
        def tracked(index,action,*args):
            issued.append(int(action))
            return step_one(index,action,*args)
        v.step_one=tracked
        for segment,(task,seed,steps) in enumerate(zip(tasks,(1847,1848),(cap//2,cap-cap//2))):
            issued.clear()
            data,episodes=collect(v,model,steps,[task],[seed],beta=.45,device="cpu",seed=23+segment,
                                  out_path=str(out/f"segment-{segment}.npz"),run_dir=str(out),save_every=32,
                                  per_env_tasks=[task])
            y=data["labels"]
            valid=(y>=0)&(y<NUM_MACROS)
            valid&=data["mask"][np.arange(len(y)),y.clip(0,NUM_MACROS-1)]
            assert len(y)==len(issued)==steps
            arrays.append({k:data[k][valid] for k in KEYS})
            np.save(out/f"executed-{segment}.npy",np.asarray(issued,dtype=np.int64))
            summaries.append(dict(task=task,seed=seed,decisions=steps,valid_teacher_labels=int(valid.sum()),
                                  learner_disagreements=int(np.count_nonzero(valid&(np.asarray(issued)!=y))),
                                  teacher_label_counts=Counter(MACROS[i] for i in y[valid]),
                                  episodes=episodes))
            (out/"collection.json").write_text(json.dumps(summaries,indent=2,ensure_ascii=False)+"\n")
    finally:
        v.close()
    combined={k:np.concatenate([d[k] for d in arrays]) for k in KEYS}
    np.savez_compressed(out/"aggregated.npz",**combined)
    y=combined["labels"]
    if len(y)<=len(original["labels"]):
        raise RuntimeError("No valid new teacher labels")
    counts=np.bincount(y,minlength=NUM_MACROS)
    f=counts/len(y)
    w=np.where(counts>0,1/np.sqrt(np.maximum(f,1e-7)),0.)
    w=torch.as_tensor(w/(w*f).sum(),dtype=torch.float32)
    opt=torch.optim.Adam(model.parameters(),lr=.00015)
    history=[]
    best=None
    losses=[]
    for i in range(1,49):
        model.train()
        batch=rng.choice(len(y),64,replace=len(y)<64)
        loss=bc_step(model,opt,to_tensors({k:combined[k][batch] for k in OBS},"cpu"),torch.from_numpy(y[batch]),w)
        if not np.isfinite(loss):
            raise ValueError("Nonfinite DAgger BC loss")
        losses.append(loss)
        if i in (24,48):
            m=validation(model,held,entries,np.array(dev))
            record=dict(update=i,mean_train_loss=float(np.mean(losses[-24:])),validation=m)
            history.append(record)
            if best is None or m["selection_score"]>best["validation"]["selection_score"]:
                best=record
                save_checkpoint(out/"bc.pt",model,dict(stage="p3_dagger",round=0,update=i))
    result=dict(original_rows=len(original["labels"]),combined_rows=len(y),decisions=cap,beta=.45,segments=summaries,
                validation_before=baseline,history=history,best=best, runtime_s=monotonic()-started)
    (out/"result.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    render_all_replays(out)
    print("DAGGER",cap,len(original["labels"]),len(y),
          [x["learner_disagreements"] for x in summaries],best["validation"]["selection_score"],flush=True)


if __name__=="__main__":
    main()

